"""Generate hardware scenarios and project one complete synthetic timing run."""

import csv
import json
import math
import sys
from pathlib import Path

from pilot import Shape

C = Shape()
TARGETS = C.batch * C.length
FULL = TARGETS * 16384
SHORT = FULL // 4
SCHEDULES = {"A": 1, "A+C": 1.25, "A+B+C": 2.25}
ALLOWANCE = 1.15


def rate_from_log(path: Path) -> float:
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if (
        not records
        or records[0].get("shape") != vars(C)
        or records[0].get("parameters") != C.parameters
    ):
        raise ValueError("use the 126M decoder at 64 × 2048")
    windows = [row for row in records if row.get("phase") == "timed"]
    indexes = [row["window"] for row in windows]
    if indexes != [1, 2, 3] or "snapshot_bytes" not in records[-1]:
        raise ValueError("incomplete run")
    if any(row["updates"] < 1 or not 0 < row["seconds"] < math.inf for row in windows):
        raise ValueError("invalid timed window")
    return (
        TARGETS
        * sum(row["updates"] for row in windows)
        / sum(row["seconds"] for row in windows)
    )


def estimates(
    label: str, rate: float, devices: int, usd_per_device_hour: float | None = None
):
    if not 0 < rate < math.inf or devices < 1:
        raise ValueError(
            "a finite positive aggregate rate and at least one device required"
        )
    if usd_per_device_hour is not None and not 0 <= usd_per_device_hour < math.inf:
        raise ValueError("device price must be finite and nonnegative")
    for targets in (SHORT, FULL):
        for study, factor in SCHEDULES.items():
            total = int(targets * factor)
            hours = total * ALLOWANCE / rate / 3600
            device_hours = hours * devices
            cost = (
                None
                if usd_per_device_hour is None
                else device_hours * usd_per_device_hour
            )
            yield {
                "scenario": label,
                "aggregate_targets_s": round(rate, 3),
                "devices": devices,
                "usd_device_hour": usd_per_device_hour,
                "targets_each": targets,
                "study": study,
                "physical_targets": total,
                "allowance_factor": ALLOWANCE,
                "wall_h": round(hours, 4),
                "device_h": round(device_hours, 4),
                "usd": None if cost is None else round(cost, 4),
                "usd_billion": None if cost is None else round(cost * 1e9 / total, 4),
                "min_targets_s_48h": math.ceil(total * ALLOWANCE / (48 * 3600)),
            }


if __name__ == "__main__":
    rows = [
        *estimates("4090 slow assumption", 25_000, 1, 0.89),
        *estimates("4090 assumption", 50_000, 1, 0.89),
        *estimates("4 borrowed 4090s assumption", 125_000, 4),
        *estimates("H100 SXM assumption", 200_000, 1, 4.39),
        *estimates(
            "M5 Max synthetic projection",
            rate_from_log(Path("results/pilot-mps.jsonl")),
            1,
        ),
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
