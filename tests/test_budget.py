import json

import pytest
import torch

from budget import FULL, C, estimates, rate_from_log
from pilot import TINY, Decoder, Shape, check_update


def test_parameter_accounting_and_tied_embedding():
    assert C.parameters == 125_854_464
    assert Shape(22, 1536, 24, 8, 4096).parameters == 604_048_896
    with torch.device("meta"):
        decoder = Decoder(C)
        assert sum(p.numel() for p in decoder.parameters()) == C.parameters
        assert decoder.embed.weight.shape == (32_768, 768)
    assert TINY.parameters == 459_392


def test_tiny_update_and_no_future_context():
    assert max(check_update("cpu").values()) == 0
    model = Decoder(TINY)
    ids = torch.zeros((1, TINY.length), dtype=torch.long)
    with torch.no_grad():
        before = model(ids)
        ids[0, -1] = 1
        after = model(ids)
    torch.testing.assert_close(before[:, :-1], after[:, :-1])
    assert not torch.equal(before[:, -1], after[:, -1])


def test_budget():
    short, short_ac, short_abc, full, ac, abc = estimates("4090", 50_000, 1, 0.89)
    assert short["targets_each"] * 4 == full["targets_each"] == FULL
    assert short_ac["physical_targets"] * 4 == ac["physical_targets"] == 2_684_354_560
    assert short_abc["physical_targets"] * 4 == abc["physical_targets"] == 4_831_838_208
    assert (short_abc["min_targets_s_48h"], abc["min_targets_s_48h"]) == (8040, 32157)
    assert abc["wall_h"] == 30.8701
    assert abc["usd"] == 27.4744
    four = list(estimates("four", 125_000, 4))[-1]
    assert four["device_h"] == 49.3921 and four["usd"] is None
    assert next(estimates("free", 1, 1, 0))["usd"] == 0
    for price in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="price"):
            list(estimates("invalid", 1, 1, price))
    with pytest.raises(ValueError):
        list(estimates("unmeasured", 0, 1))


def test_elapsed_time_weighting_and_incomplete_runs(tmp_path):
    path = tmp_path / "pilot.jsonl"
    path.write_text("")
    with pytest.raises(ValueError):
        rate_from_log(path)
    rows = [{"parameters": C.parameters, "shape": vars(C)}]
    for i in range(1, 4):
        rows.append({"phase": "timed", "window": i, "seconds": i, "updates": 1})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        rate_from_log(path)
    path.write_text(path.read_text() + '{"snapshot_bytes": 100}\n')
    assert rate_from_log(path) == 65536
