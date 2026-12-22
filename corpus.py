"""Small family-level corpus audit, independent of the tokenizer."""

import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256


def split(family: str) -> str:
    """Assign the whole connected component before learning a vocabulary."""
    key = sha256(f"42|{family}".encode()).digest()
    bucket = int.from_bytes(key[:8], "big") % 100
    return {0: "validation", 1: "test"}.get(bucket, "train")


@dataclass(frozen=True)
class Record:
    id: str
    aliases: tuple[str, ...]
    text: str


def words(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())


def trigrams(text: str) -> set[tuple[str, str, str]]:
    tokens = words(text)
    return set(zip(tokens, tokens[1:], tokens[2:], strict=False))


def cluster(
    records: list[Record], reserved: tuple[str, ...] = ()
) -> dict[str, dict[str, str]]:
    """Use one split for both cleanup rules, even across providers."""
    parent = {r.id: r.id for r in records}
    if len(parent) != len(records):
        raise ValueError("Repeated record ID")

    def root(key: str) -> str:
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(a: str, b: str) -> None:
        x, y = root(a), root(b)
        parent[max(x, y)] = min(x, y)

    owners: dict[str, str] = {}
    exact: dict[str, str] = {}
    near: dict[str, str] = {}
    postings = defaultdict(list)
    signatures = {}
    held = set()
    probes = set()
    for sentence in reserved:
        tokens = words(sentence)
        if not tokens:
            raise ValueError("Empty evaluation example")
        for i in range(max(1, len(tokens) - 12)):
            probes.add(" " + " ".join(tokens[i : i + 13]) + " ")
    for r in sorted(records, key=lambda item: item.id):
        clean = " ".join(unicodedata.normalize("NFC", r.text).split())
        if not clean or not r.id or not r.aliases or not all(r.aliases):
            raise ValueError("Empty content or identifier")
        if probes:
            stream = f" {' '.join(words(clean))} "
            if any(probe in stream for probe in probes):
                held.add(r.id)
        for key in r.aliases:
            join(r.id, owners.setdefault(key, r.id))
        same = exact.setdefault(clean, r.id)
        if same != r.id:
            join(r.id, same)
            near[r.id] = near[same]
            continue
        grams = trigrams(clean)
        signatures[r.id] = grams
        near[r.id] = r.id
        # shortcut: compare every pair sharing a trigram, use indexed candidates for a full corpus.
        for other in sorted({k for gram in grams for k in postings[gram]}):
            old = signatures[other]
            if 5 * len(grams & old) >= 4 * len(grams | old):
                join(r.id, other)
                if near[other] == other:
                    near[r.id] = min(near[r.id], other)
        for gram in grams:
            postings[gram].append(r.id)
    blocked = {root(i) for i in held}
    return {
        r.id: {
            "family": root(r.id),
            "split": "quarantine" if root(r.id) in blocked else split(root(r.id)),
            "exact": exact[" ".join(unicodedata.normalize("NFC", r.text).split())],
            "near": near[r.id],
        }
        for r in records
    }


def example() -> dict[str, dict[str, str]]:
    common = (
        "In this example we measure the amount of water in a sealed vessel "
        "at three points during the experiment and compare each reading "
        "with the initial reading. The mass in grams was "
    )
    reserved = "The kitchen doors outside the old library are blue."
    rows = [
        Record("a", ("book:1",), common + "6"),
        Record("b", ("book:1",), common + "6"),
        Record("c", ("book:2",), common + "9"),
        Record("d", ("doi:10.example/r",), reserved),
        Record("e", ("doi:10.example/r", "arxiv:sample"), "An unrelated revision."),
        Record("f", ("arxiv:sample",), "A short abstract."),
    ]
    return cluster(rows, (reserved,))


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))
