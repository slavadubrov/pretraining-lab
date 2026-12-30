"""Fit two byte BPEs on the same generated families. No third-party data or models."""

import json
import math
import os
import platform
import random
import re
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from corpus import split

os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path("generated/tokenizer")
SIZES = (16_384, 32_768)
SPECIAL = ["<pad>", "<bos>", "<eos>"]
BLOCK = 2048
# Constant mix for fitting in 64 KiB units, then max(early, constant) blocks/update.
POOLS = {
    "wiki": (14, 16, "The boiling point of water at {n} Pa was recorded in {place}."),
    "books": (15, 16, "In {place} we found {n} pages of the old journal in a box."),
    "qa": (13, 14, "How far is {place}? The map shows {n} m from here."),
    "lessons": (2, 2, "Read the {place} chart. Divide {n} by ten and give the units."),
    "code": (8, 8, "if sample_{place} > {n}:\n    return sample_{place}"),
    "math": (3, 3, "For x_{place} = {n}, find x_{place} ** 2 + 1."),
    "papers": (6, 6, "We measured {n} particles in the {place} sample at 100 °C."),
    "abstracts": (3, 3, "We estimate the mean mass of {n} grains from {place}."),
}
PROBES = [
    "The boiling point of water",
    "100 °C",
    "100°C",
    "water",
    " water",
    "café",
    "cafe\u0301",
    "x\u0308",
    "вода",
    "水",
    "ماء",
    "ΔT = −3.5 °C",
    "012345678901234567890",
    "ok.",
    "ok.\n",
    "ok.\r\n\t  ",
    "print('<eos>')",
    "<pad><bos><eos>",
    "if temp_C:\n    return temp_C + 273.15",
]


def document(family: str, template: str, length: int) -> str:
    rng = random.Random(family)
    lines = []
    for _ in range(length // len(template.format(place="bcdfg", n=12345).encode()) + 1):
        place = "".join(rng.choices("bcdfghjklmnprstv", k=5))
        lines.append(template.format(place=place, n=rng.randrange(10000, 99999)))
    # Generated examples have fixed byte lengths. Never cut a multibyte character.
    raw = "\n".join(lines).encode()[:length]
    if raw.endswith(b"\xc2"):
        raw = raw[:-1] + b" "
    return raw.decode()


def fixture() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    fit, validation = {}, {}
    seen = set()
    for pool, (units, _, template) in POOLS.items():
        fit[pool], validation[pool] = [], []
        for i in range(20_000):
            family = f"synthetic-{pool}-{i}"
            partition = split(family)
            if partition == "train" and len(fit[pool]) < units * 16:
                rows, length = fit[pool], 4096
            elif partition == "validation" and len(validation[pool]) < 24:
                rows = validation[pool]
                length = 4096 + 384 * len(rows)
            else:
                continue
            text = document(family, template, length)
            if text in seen or family in text:
                raise ValueError(f"duplicate or metadata in {family}")
            seen.add(text)
            rows.append(text)
            if len(fit[pool]) == units * 16 and len(validation[pool]) == 24:
                break
        else:
            raise ValueError(f"insufficient families in {pool}")
    return fit, validation


def fit_bpe(training: list[str], size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL,
        show_progress=False,
    )
    tok.train_from_iterator(training, trainer)
    if tok.get_vocab_size() != size or [tok.token_to_id(x) for x in SPECIAL] != [
        0,
        1,
        2,
    ]:
        raise ValueError("wrong vocabulary size or control IDs")
    return tok


def load_bpe(path: Path) -> Tokenizer:
    tok = Tokenizer.from_file(str(path))
    # This runtime flag is absent from tokenizer.json. Treat literal markers as text.
    tok.encode_special_tokens = True
    return tok


def encode(tok: Tokenizer, text: str) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False).ids
    if any(i < 3 for i in ids) or tok.decode(ids).encode() != text.encode():
        raise ValueError("reserved ID or failed round trip")
    return ids


def validation_metrics(tok: Tokenizer, rows: list[str]) -> dict:
    counts = [len(encode(tok, s)) for s in rows]
    sizes = [len(s.encode()) for s in rows]
    density = sorted(1024 * n / b for n, b in zip(counts, sizes, strict=True))
    seconds = []
    for _ in range(5):
        start = time.perf_counter()
        for row in rows:
            _ = tok.encode(row, add_special_tokens=False).ids
        seconds.append(time.perf_counter() - start)
    return {
        "documents": len(rows),
        "bytes": sum(sizes),
        "ids": sum(counts),
        "bytes_per_id": sum(sizes) / sum(counts),
        "p95_ids_per_kib": density[math.ceil(0.95 * len(density)) - 1],
        "over_window": sum(n > BLOCK for n in counts),
        "excess_ids": sum(max(0, n - BLOCK) for n in counts),
        "seconds": seconds,
        "ids_per_second": round(sum(counts) / median(seconds)),
        "bytes_per_second": round(sum(sizes) / median(seconds)),
    }


def write_stream(
    tok: Tokenizer, rows: list[str], path: Path, *, start_id: int, block_size: int
) -> dict:
    """Write one document at a time and preserve an existing shard on failure."""
    digest = sha256()
    targets = 0
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("wb") as stream:
            first = start_id.to_bytes(2, "little")
            stream.write(first)
            digest.update(first)
            for row in rows:
                ids = encode(tok, row)
                ids.append(2)
                chunk = np.asarray(ids, dtype="<u2").tobytes()
                stream.write(chunk)
                digest.update(chunk)
                targets += len(ids)
        staged.replace(path)
    blocks, tail = divmod(targets, block_size)
    return {
        "file": path.name,
        "sha256": digest.hexdigest(),
        "documents": len(rows),
        "bytes": sum(len(s.encode()) for s in rows),
        "targets": targets,
        "blocks": blocks,
        "dropped_tail": tail,
    }


def shard(tok: Tokenizer, rows: list[str], path: Path, quota: int) -> dict:
    result = write_stream(tok, rows, path, start_id=1, block_size=BLOCK)
    result["shortage"] = {
        str(n): max(0, n * quota - result["blocks"]) for n in (4096, 16384)
    }
    return result


def prefer_small(small: dict, large: dict) -> bool:
    return all(
        small[p]["ids"] * 100 <= large[p]["ids"] * 105
        and small[p]["over_window"] <= large[p]["over_window"]
        for p in POOLS
    )


def main() -> None:
    ROOT.mkdir(exist_ok=True, parents=True)
    training, validation = fixture()
    rows = [s for group in training.values() for s in group]
    result = {
        "source": "synthetic",
        "split_seed": 42,
        "python": platform.python_version(),
        "tokenizers": tokenizers.__version__,
        "platform": platform.system(),
        "machine": platform.machine(),
        "fit_sha256": sha256("".join(rows).encode()).hexdigest(),
        "validation_sha256": sha256(json.dumps(validation).encode()).hexdigest(),
    }
    for size in SIZES:
        path = ROOT / f"{size}.json"
        fit_bpe(rows, size).save(str(path))
        unsafe = Tokenizer.from_file(str(path))
        literal = "print('<eos>')"
        broken_ids = unsafe.encode(literal, add_special_tokens=False).ids
        tok = load_bpe(path)
        result[str(size)] = {
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "default_literal_ids": broken_ids,
            "default_decoded": unsafe.decode(broken_ids),
            "probes": {s: encode(tok, s) for s in PROBES},
            "validation": {
                p: validation_metrics(tok, values) for p, values in validation.items()
            },
            "train": {
                p: shard(tok, values, ROOT / f"{size}-{p}.u16", POOLS[p][1])
                for p, values in training.items()
            },
        }
    result["fixture_choice"] = (
        16384
        if prefer_small(result["16384"]["validation"], result["32768"]["validation"])
        else 32768
    )
    small, large = (load_bpe(ROOT / f"{n}.json").get_vocab() for n in SIZES)
    if any(large.get(piece) != idx for piece, idx in small.items()):
        raise ValueError("the two fits do not share their first 16,384 IDs")
    extra = large.keys() - small.keys()
    result["extra_rows"] = {
        "digits": sum(bool(re.fullmatch("Ġ?[0-9]+", piece)) for piece in extra),
        "name_fragments": sum(
            bool(re.fullmatch("Ġ?[bcdfghjklmnprstv]+", piece)) for piece in extra
        ),
    }
    (ROOT / "report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
