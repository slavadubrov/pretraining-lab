import math

import numpy as np
import pytest

from study import (
    EARLY,
    LATE,
    STEADY,
    Score,
    batches,
    paired_bpb,
    score_document,
    signatures,
)
from tokenizer import POOLS


def test_same_documents_different_timing():
    assert tuple((b, max(a, b)) for a, b in zip(EARLY, STEADY, strict=True)) == tuple(
        v[:2] for v in POOLS.values()
    )
    a = batches([EARLY] * 8)
    b = batches([STEADY] * 8)
    c = batches([EARLY] * 6 + [LATE] * 2)
    assert a[:6] == c[:6] and signatures(a[:6]) == signatures(c[:6])
    assert signatures(c) == signatures(b) != signatures(a)
    for world in (1, 2, 4):
        assert [
            row
            for batch in c
            for rank in range(world)
            for row in batch[rank * 64 // world : (rank + 1) * 64 // world]
        ] == [row for batch in c for row in batch]
    c[-1][-1] = c[-1][-2]
    with pytest.raises(ValueError, match="repeated"):
        signatures(c)
    with pytest.raises(ValueError, match="repeated"):
        signatures(a[:6] + batches([LATE] * 2))


def test_document_reset_and_partial_last_block():
    seen = []

    def predict(x):
        seen.append(x)
        return [[0.5, 0.5]] * len(x)

    a = score_document([0, 1, 1, 0], "abc", predict, 2)
    b = score_document([0, 1], "é", predict, 2)
    assert seen == [[0, 1], [1], [0]]
    assert a.nats == pytest.approx(3 * math.log(2))
    assert a.size == 3 and b.size == 2
    with pytest.raises(ValueError):
        score_document([0], "", predict, 2)


def test_paired_scores_keep_families_together():
    base = {"a": Score(3 * math.log(2), 3), "b": Score(math.log(2), 2)}
    new = {k: Score(v.nats * 0.9, v.size) for k, v in base.items()}
    rng = np.random.default_rng(20261222)
    draws = paired_bpb(base, new, rng)
    assert draws[0] == pytest.approx((0.8, 0.72))
    gain = 1 - draws[1:, 1] / draws[1:, 0]
    assert np.quantile(gain, [0.025, 0.975]) == pytest.approx([0.1, 0.1])
    with pytest.raises(ValueError):
        paired_bpb(base, {"a": base["a"]}, rng)
    with pytest.raises(ValueError):
        paired_bpb({}, {}, rng)
