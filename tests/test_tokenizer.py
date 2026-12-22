import json
from hashlib import sha256
from pathlib import Path

import pytest

from tokenizer import POOLS, encode, fit_bpe, fixture, load_bpe, prefer_small, shard


def test_literal_marker_and_packed_boundaries(tmp_path: Path) -> None:
    path = tmp_path / "small.json"
    tok = fit_bpe(["abc", "ab"], 260)
    tok.save(str(path))
    with pytest.raises(ValueError, match="reserved ID"):
        encode(tok, "<eos>")
    restored = load_bpe(path)
    assert 2 not in encode(restored, " вода\n<eos>")
    result = shard(restored, ["x" * 2047, "y"], tmp_path / "test.u16", 1)
    assert result["blocks"] == 1
    assert result["dropped_tail"] == 2
    assert result["shortage"]["4096"] == 4095


def test_decision_is_per_pool() -> None:
    baseline = {p: {"ids": 100, "over_window": 0} for p in POOLS}
    small = {p: {"ids": 105, "over_window": 0} for p in POOLS}
    assert prefer_small(small, baseline)
    small["math"]["ids"] += 1
    assert not prefer_small(small, baseline)
    small["math"] = {"ids": 99, "over_window": 1}
    assert not prefer_small(small, baseline)


def test_fixture_uses_the_same_training_and_validation_bytes() -> None:
    fit, validation = fixture()
    report = json.loads(Path("results/tokenizer.json").read_text())
    for pool, (units, _, _) in POOLS.items():
        assert sum(len(row.encode()) for row in fit[pool]) == units * 65536
        assert len(validation[pool]) == 24
    training = "".join(row for rows in fit.values() for row in rows)
    assert sha256(training.encode()).hexdigest() == report["fit_sha256"]
    assert (
        sha256(json.dumps(validation).encode()).hexdigest()
        == report["validation_sha256"]
    )
