"""Small checks for block order and paired scoring before a training run."""

import hashlib
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

EARLY = (16, 16, 14, 2, 8, 2, 4, 2)
LATE = (8, 12, 10, 2, 8, 6, 12, 6)
STEADY = tuple((3 * a + c) // 4 for a, c in zip(EARLY, LATE, strict=True))
type Block = tuple[int, int]


def batches(quotas: Iterable[tuple[int, ...]]) -> list[list[Block]]:
    """Each ID is a pool and its offset in that pool's pre-shuffled stream."""
    offsets = [0] * len(EARLY)
    result = []
    for counts in quotas:
        if len(counts) != len(offsets) or sum(counts) != 64 or min(counts) < 1:
            raise ValueError("invalid source counts")
        batch = []
        for pool, count in enumerate(counts):
            first = offsets[pool]
            batch.extend((pool, n) for n in range(first, first + count))
            offsets[pool] += count
        result.append(batch)
    return result


def signatures(run: Sequence[Sequence[Block]]) -> tuple[str, ...]:
    digests = [hashlib.sha256() for _ in EARLY]
    offsets = [0] * len(EARLY)
    for batch in run:
        if len(batch) != 64:
            raise ValueError("partial update")
        for pool, index in batch:
            if not 0 <= pool < len(EARLY) or index != offsets[pool]:
                raise ValueError("missing, reordered or repeated block")
            digests[pool].update(f"{pool}/{index}\n".encode())
            offsets[pool] += 1
    return tuple(d.hexdigest() for d in digests)


@dataclass(frozen=True)
class Score:
    nats: float
    size: int


def score_document(
    ids: list[int],
    text: str,
    predict: Callable[[list[int]], Sequence[Sequence[float]]],
    context: int,
) -> Score:
    """Supply BOS followed by text IDs, with no EOS or padding. Return summed loss."""
    if len(ids) < 2 or not text or context <= 0:
        raise ValueError("need text, context and at least one target")
    total = 0.0
    for start in range(0, len(ids) - 1, context):
        block = ids[start : start + context + 1]
        probs = predict(block[:-1])
        for row, target in zip(probs, block[1:], strict=True):
            if not 0 <= target < len(row):
                raise ValueError("invalid token ID")
            p = row[target]
            if not 0 < p <= 1:
                raise ValueError("invalid target probability")
            total -= math.log(p)
    return Score(total, len(text.encode()))


def paired_bpb(
    reference: dict[str, Score], candidate: dict[str, Score], rng: np.random.Generator
) -> np.ndarray:
    """One summed score per family. Return observed BPB pair then paired bootstrap draws."""
    if not reference or reference.keys() != candidate.keys():
        raise ValueError("mismatched or empty family panels")
    rows = []
    for key in sorted(reference):
        a, b = reference[key], candidate[key]
        if (
            a.size != b.size
            or a.size <= 0
            or not all(math.isfinite(x) and x >= 0 for x in (a.nats, b.nats))
        ):
            raise ValueError("invalid scores or byte counts")
        rows.append((a.nats, b.nats, a.size))
    scores = np.array(rows)
    totals = np.empty((10001, 3))
    totals[0] = scores.sum(axis=0)
    for i in range(1, len(totals)):
        totals[i] = scores[rng.integers(len(rows), size=len(rows))].sum(axis=0)
    return totals[:, :2] / (totals[:, 2:] * math.log(2))
