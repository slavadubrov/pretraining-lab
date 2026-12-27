"""Build a small development corpus. Keep this cohort out of future final tests."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from corpus import Record, cluster
from corpus_sources import SOURCES, check, fetch, json_lines, metadata
from pilot import TINY
from tokenizer import fit_bpe, load_bpe, write_stream

SAMPLE = {
    "path": "arxiv-abstracts-dolma-0001.json.gz",
    "sample_bytes": 524288,
    "sample_sha256": "f3c2c80e4bfa56ebea38e8815f40f181c1ec3d3d0102186b7e66b0c45f4cce64",
}
CC0 = "Creative Commons Zero - Public Domain - https://creativecommons.org/publicdomain/zero/1.0/"


def abstracts() -> list[Record]:
    with TemporaryDirectory() as tmp:
        path = fetch(Path(tmp), SOURCES[-1], SAMPLE)
        rows = json_lines(check(path, SAMPLE))
    if len(rows) != 1002:
        raise ValueError("unexpected number of complete abstracts")
    return [abstract_record(row) for row in rows]


def abstract_record(row: dict) -> Record:
    if metadata(row).get("license") != CC0:
        raise ValueError("unexpected abstract license")
    key = "arxiv:" + row["id"].casefold()
    return Record(key, (re.sub(r"v[0-9]+$", "", key),), row["text"])


def local_records(raw: bytes) -> list[Record]:
    records = []
    for i, line in enumerate(raw.splitlines(), 1):
        row = json.loads(line.decode("utf-8"))
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip()
            for k in ("id", "family", "text")
        ):
            raise ValueError(
                f"line {i} requires nonempty strings for id, family and text"
            )
        records.append(Record(row["id"], (row["family"],), row["text"]))
    return records


def prepare(records: list[Record], output: Path, *, source: dict | None = None) -> dict:
    """Use the minimum record ID in each family as both its representative and split key."""
    if output.exists():
        raise FileExistsError(output)
    index = cluster(records)
    excluded = {
        index[r.id]["family"]
        for r in records
        if re.search(r"@|://|www\.", r.text, re.IGNORECASE)
    }
    groups = {"train": [], "validation": [], "test": []}
    for r in sorted(records, key=lambda x: x.id):
        if r.id == index[r.id]["family"] and r.id not in excluded:
            groups[index[r.id]["split"]].append(r)
    train = [r.text for r in groups["train"]]
    validation = [r.text for r in groups["validation"]]
    if not train or not validation:
        raise ValueError("need both training and validation families after filtering")
    tokenizer = fit_bpe(train, TINY.vocab)
    output.mkdir(parents=True)
    vocab = output / "tokenizer.json"
    tokenizer.save(str(vocab))
    data = write_stream(
        load_bpe(vocab), train, output / "train.u16", start_id=2, block_size=TINY.length
    )
    panel = output / "validation.json"
    panel.write_text(
        json.dumps(validation, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    manifest = {
        "development_only": True,
        "source": source or {"kind": "in-memory"},
        "counts": {
            "input_records": len(records),
            "excluded_contact_families": len(excluded),
            "other_family_members": sum(r.id != index[r.id]["family"] for r in records),
            **{part: len(rows) for part, rows in groups.items()},
        },
        "family_sha256": {
            part: [sha256(r.id.encode()).hexdigest() for r in rows]
            for part, rows in groups.items()
        },
        "sha256": {
            vocab.name: sha256(vocab.read_bytes()).hexdigest(),
            data["file"]: data["sha256"],
            panel.name: sha256(panel.read_bytes()).hexdigest(),
        },
        "block_size": TINY.length,
        "start_id": 2,
        **{k: data[k] for k in ("targets", "blocks", "dropped_tail")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--jsonl", type=Path, help="reviewed local JSONL with id, family and text"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    if args.jsonl:
        raw = args.jsonl.read_bytes()
        source = {"kind": "local-jsonl", "sha256": sha256(raw).hexdigest()}
        records = local_records(raw)
    else:
        source = {
            "repo": SOURCES[-1]["repo"],
            "revision": SOURCES[-1]["revision"],
            **SAMPLE,
        }
        records = abstracts()
    manifest = prepare(records, args.output, source=source)
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
