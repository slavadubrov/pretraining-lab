"""Build a private eight-pool rehearsal from reviewed, family-labelled JSONL."""

import argparse
import json
import random
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from corpus import split, words
from study import EARLY, STEADY
from tokenizer import (
    BLOCK,
    POOLS,
    PROBES,
    SIZES,
    encode,
    fit_bpe,
    load_bpe,
    prefer_small,
)

NAMES = tuple(POOLS)
TARGETS = tuple(map(max, EARLY, STEADY))
PAIRS = {
    "books": {"doab_filtered", "project_gutenberg_filtered"},
    "lessons": {"pressbooks_filtered", "libretexts_filtered"},
}


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


@dataclass(frozen=True)
class Document:
    family: str
    group: str
    text: str


class Exclusions:
    """Compare normalized contiguous word spans. Index short benchmark sentences too."""

    def __init__(self):
        self.long = set()
        self.short = defaultdict(set)

    def add(self, text: str) -> None:
        w = words(text)
        if len(w) == 1:
            raise ValueError("reserved text needs at least two words")
        if 0 < len(w) < 13:
            self.short[tuple(w[:2])].add(tuple(w))
        for i in range(len(w) - 12):
            self.long.add(tuple(w[i : i + 13]))

    def matches(self, text: str) -> bool:
        w = words(text)
        for i in range(len(w)):
            if i + 13 <= len(w) and tuple(w[i : i + 13]) in self.long:
                return True
            candidates = self.short.get(tuple(w[i : i + 2]), ())
            if candidates and any(tuple(w[i : i + len(s)]) == s for s in candidates):
                return True
        return False


def validation_order(docs: list[Document]) -> list[str]:
    """Prefer distinct sites and families in the three-document progress sample."""
    random.Random(42).shuffle(docs)
    groups = set()
    families = set()
    ordered = [[], [], []]
    for d in docs:
        rank = 2 if d.family in families else int(d.group in groups)
        ordered[rank].append(d.text)
        groups.add(d.group)
        families.add(d.family)
    return [s for group in ordered for s in group]


def read_pools(root: Path, reserved: Path):
    exclusions = Exclusions()
    with reserved.open() as f:
        for line in f:
            exclusions.add(json.loads(line))
    if not exclusions.long and not exclusions.short:
        raise ValueError("empty exclusions")
    inputs = {"reserved": checksum(reserved)}
    rows = {name: [] for name in NAMES}
    ids = set()
    seen = {}
    rejected = set()
    sites = {}
    for name in NAMES:
        path = root / f"{name}.jsonl"
        inputs[name] = checksum(path)
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                if any(
                    not isinstance(r[k], str) or not r[k].strip()
                    for k in ("id", "family", "text", "source", "license")
                ):
                    raise ValueError(f"{name}: missing provenance or empty document")
                family, text = r["family"], r["text"]
                if r["id"] in ids:
                    raise ValueError("duplicate document ID")
                ids.add(r["id"])
                part = split(family)
                if r.get("split", part) != part:
                    raise ValueError("inconsistent family split")
                if part == "test":
                    continue
                group = name
                if name in PAIRS:
                    group = r["source"].split("/")[-1]
                if name in {"qa", "math"}:
                    site = (
                        r["site"]
                        .lower()
                        .replace(
                            "writers.stackexchange.com", "writing.stackexchange.com"
                        )
                    )
                    if not site or sites.setdefault(site, name) != name:
                        raise ValueError("ambiguous Q&A site")
                    group = site if name == "qa" or part == "validation" else name
                fingerprint = sha256(
                    " ".join(
                        unicodedata.normalize("NFC", text).casefold().split()
                    ).encode()
                ).digest()
                if fingerprint in seen or (
                    part == "validation" and exclusions.matches(text)
                ):
                    rejected.update((family, seen.get(fingerprint, family)))
                    continue
                seen[fingerprint] = family
                rows[name].append(Document(family, group, text))
        print("loaded", name, len(rows[name]), flush=True)
    validation = {}
    for name, docs in rows.items():
        validation[name] = validation_order(
            [
                d
                for d in docs
                if d.family not in rejected and split(d.family) == "validation"
            ]
        )
        if not validation[name]:
            raise ValueError(f"{name}: no validation documents")
        for text in validation[name]:
            exclusions.add(text)
    for name, docs in rows.items():
        for d in docs:
            if split(d.family) == "train" and exclusions.matches(d.text):
                rejected.add(d.family)
        print("checked overlaps", name, len(rejected), flush=True)
    for name, docs in rows.items():
        rows[name] = [
            d for d in docs if d.family not in rejected and split(d.family) == "train"
        ]
        random.Random(42).shuffle(rows[name])
        print(
            "train",
            name,
            len(rows[name]),
            sum(len(d.text.encode()) for d in rows[name]),
            flush=True,
        )
    return rows, validation, inputs, len(rejected)


def sample_bytes(docs: list[Document], size: int) -> list[str]:
    parts = []
    for doc in docs:
        part = doc.text.encode()[:size].decode("utf-8", errors="ignore")
        if part:
            parts.append(part)
            size -= len(part.encode())
        if size == 0:
            return parts
    raise ValueError(f"short by {size} training bytes")


def choose(rows, validation, out: Path) -> dict:
    samples = []
    for name, n in zip(NAMES, STEADY, strict=True):
        groups = defaultdict(list)
        for d in rows[name]:
            groups[d.group].append(d)
        # Match paired sources and distribute the Q&A fit across eligible sites.
        remaining = n * 2**20
        keys = sorted(
            groups, key=lambda k: sum(len(d.text.encode()) for d in groups[k])
        )
        for i, k in enumerate(keys):
            available = sum(len(d.text.encode()) for d in groups[k])
            budget = min(available, remaining // (len(keys) - i))
            if name == "qa":
                budget = min(budget, (n * 2**20) // 5)
            if budget:
                samples.extend(sample_bytes(groups[k], budget))
            remaining -= budget
        if remaining:
            raise ValueError(f"{name}: short by {remaining} bytes for BPE")
    report = {
        "fit_bytes": sum(len(s.encode()) for s in samples),
        "fit_sha256": sha256(json.dumps(samples).encode()).hexdigest(),
    }
    for size in SIZES:
        path = out / f"{size}.json"
        fit_bpe(samples, size).save(str(path))
        tok = load_bpe(path)
        for s in PROBES:
            encode(tok, s)
        metrics = {}
        for name, texts in validation.items():
            counts = [len(encode(tok, s)) for s in texts]
            metrics[name] = {
                "documents": len(texts),
                "bytes": sum(len(s.encode()) for s in texts),
                "ids": sum(counts),
                "over_window": sum(n > BLOCK for n in counts),
            }
        report[str(size)] = {"sha256": checksum(path), "validation": metrics}
        print("validated BPE", size, flush=True)
    choice = (
        16384 if prefer_small(*(report[str(n)]["validation"] for n in SIZES)) else 32768
    )
    report["vocab"] = choice
    (out / f"{choice}.json").replace(out / "tokenizer.json")
    return report


def make_blocks(tok: Tokenizer, docs: list[Document]):
    """Drop one partial tail. Consecutive rows share just the context ID."""
    tail = [2]
    for doc in docs:
        tail.extend(encode(tok, doc.text))
        tail.append(2)
        end = (len(tail) - 1) // BLOCK * BLOCK
        for start in range(0, end, BLOCK):
            yield np.asarray(tail[start : start + BLOCK + 1], dtype="<u2")
        tail = tail[end:]


def pack(
    name: str,
    docs: list[Document],
    tok: Tokenizer,
    path: Path,
    count: int,
    seen: set[bytes],
) -> dict:
    groups = defaultdict(list)
    for doc in docs:
        groups[doc.group].append(doc)
    if name in PAIRS and set(groups) != PAIRS[name]:
        raise ValueError(f"{name}: missing paired source")
    streams = {k: make_blocks(tok, groups[k]) for k in sorted(groups)}
    used = Counter()
    duplicates = 0
    data = np.lib.format.open_memmap(
        path, mode="w+", dtype="<u2", shape=(count, BLOCK + 1)
    )
    # B and C read the same shorter prefix. Respect the cap at both endpoints.
    endpoints = [count * 13 // 14, count] if name == "qa" else [count]
    i = 0
    for end in endpoints:
        while i < end:
            before = i
            for key, stream in streams.items():
                if name == "qa" and used[key] >= end // 5:
                    continue
                for block in stream:
                    digest = sha256(block[1:]).digest()
                    if digest in seen:
                        duplicates += 1
                        continue
                    seen.add(digest)
                    data[i] = block
                    used[key] += 1
                    i += 1
                    break
                if i == end:
                    break
            if i == before or (
                name in PAIRS and max(used.values(), default=0) * 2 > i + 1
            ):
                raise ValueError(
                    f"{name}: insufficient unique blocks for {end} at {dict(used)}"
                )
        if name in PAIRS and len(set(used.values())) != 1:
            raise ValueError("unbalanced sources")
    data.flush()
    return {
        "blocks": i,
        "by_source": dict(used),
        "duplicate_blocks_skipped": duplicates,
    }


def prepare(root: Path, reserved: Path, destination: Path, steps: int) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows, validation, inputs, rejected = read_pools(root, reserved)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "data"
        out.mkdir()
        choice = choose(rows, validation, out)
        tok = load_bpe(out / "tokenizer.json")
        # Score a small, fixed validation sample during training. Keep full documents.
        panel = {k: v[:3] for k, v in validation.items()}
        (out / "validation.json").write_text(json.dumps(panel))
        pools = {}
        seen = set()
        for name, n in zip(NAMES, TARGETS, strict=True):
            info = pack(name, rows[name], tok, out / f"{name}.npy", steps * n, seen)
            pools[name] = {
                **info,
                "documents": len(rows[name]),
                "families": len({d.family for d in rows[name]}),
                "bytes": sum(len(d.text.encode()) for d in rows[name]),
            }
            print(name, info, flush=True)
        manifest = {
            "schema": 1,
            "steps": steps,
            "length": BLOCK,
            "inputs": inputs,
            "excluded_families": rejected,
            "bpe": choice,
            "pools": pools,
            "sha256": {p.name: checksum(p) for p in sorted(out.iterdir())},
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        out.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reserved", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, choices=[512, 4096, 16384], default=512)
    args = parser.parse_args()
    prepare(args.source, args.reserved, args.output, args.steps)
