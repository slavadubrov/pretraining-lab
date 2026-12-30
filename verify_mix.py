"""Audit the completed local rehearsal against its data, checkpoints and reports."""

import argparse
import json
import math
import os
from hashlib import sha256
from pathlib import Path

import torch

from pilot import Shape
from prepare_mix import NAMES
from train_mix import Runner, compare, counts


def verify(runner: Runner):
    runner.setup()
    end = runner.steps
    prefix = 3 * end // 4
    reports = {}
    for arm in "ABC":
        report = json.loads((runner.out / f"{arm}.json").read_bytes())
        history, scores = runner.restore(runner.out / f"{arm}.pt", arm)
        cursors = counts(arm, end, end)
        if (
            len(history) != end
            or report["arm"] != arm
            or report["config"] != runner.config
            or report["updates"] != history
            or tuple(report["cursors"]) != cursors
            or report["validation_bytes"] != runner.sizes
            or report["validation"] != {str(k): v for k, v in scores.items()}
            or set(scores) != {0, prefix, end}
            or tuple(report["hashes"]) != runner.state_hashes()
        ):
            raise ValueError(f"{arm} report or checkpoint mismatch")
        if not all(
            math.isfinite(row[key]) and row[key] >= 0
            for row in history
            for key in ("loss", "norm")
        ):
            raise ValueError(f"{arm} invalid training metrics")
        for score in scores.values():
            if set(score) != set(NAMES) or not all(
                math.isfinite(v) and v >= 0 for v in score.values()
            ):
                raise ValueError(f"{arm} invalid validation")
        if report["streams"] != [
            sha256(stream[:n]).hexdigest()
            for stream, n in zip(runner.streams, cursors, strict=True)
        ]:
            raise ValueError(f"{arm} stream mismatch")
        reports[arm] = report
    history, scores = runner.restore(runner.out / "parent.pt", "C")
    if (
        len(history) != prefix
        or set(scores) != {0, prefix}
        or any(
            report["updates"][:prefix] != history
            or any(report["validation"][str(k)] != v for k, v in scores.items())
            for report in (reports["A"], reports["C"])
        )
    ):
        raise ValueError("branch checkpoint mismatch")
    if reports["A"]["validation"]["0"] != reports["B"]["validation"]["0"]:
        raise ValueError("initial validation mismatch")
    compare(runner.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    config = json.loads((args.out / "A.json").read_bytes())["config"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    shape = Shape(vocab=config["shape"]["vocab"])
    verify(
        Runner(
            args.data,
            args.out,
            config["device"],
            config["micro"],
            shape,
            native_gqa=config.get("native_gqa", False),
        )
    )
