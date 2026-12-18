#!/usr/bin/env python3
"""Aggregate successful measurement records from a benchmark campaign."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


METRICS = ("solve_ms", "io_ms", "validation_ms", "total_ms")


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def read_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on {path}:{line_number}: {error}") from error
    return records


def aggregate_campaign(campaign_dir: Path) -> dict[str, Any]:
    records = read_records(campaign_dir / "raw.jsonl")
    measurements = [record for record in records if record.get("phase") == "measurement"]
    passed = [
        record
        for record in measurements
        if record.get("runner_status") == "passed"
        and record.get("solver_result", {}).get("status") == "success"
    ]

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in passed:
        grouped[record["config_id"]].append(record)

    summary_dir = campaign_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "config_id",
        "dataset_id",
        "solver",
        "backend",
        "threads",
        "block_size",
        "valid_runs",
    ]
    for metric in METRICS:
        fieldnames.extend(
            [
                f"{metric}_median",
                f"{metric}_min",
                f"{metric}_max",
                f"{metric}_q1",
                f"{metric}_q3",
            ]
        )

    rows: list[dict[str, Any]] = []
    for config_id, items in sorted(grouped.items()):
        first = items[0]
        case = first["case"]
        row: dict[str, Any] = {
            "config_id": config_id,
            "dataset_id": case["dataset_id"],
            "solver": case["solver"],
            "backend": case["backend"],
            "threads": case["threads"],
            "block_size": case["block_size"],
            "valid_runs": len(items),
        }
        for metric in METRICS:
            values = [float(item["solver_result"][metric]) for item in items]
            row[f"{metric}_median"] = statistics.median(values)
            row[f"{metric}_min"] = min(values)
            row[f"{metric}_max"] = max(values)
            row[f"{metric}_q1"] = percentile(values, 0.25)
            row[f"{metric}_q3"] = percentile(values, 0.75)
        rows.append(row)

    with (summary_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    status_counts: dict[str, int] = defaultdict(int)
    for record in measurements:
        status_counts[record.get("runner_status", "unknown")] += 1

    report = {
        "schema_version": 1,
        "total_records": len(records),
        "warmup_records": len(records) - len(measurements),
        "measurement_records": len(measurements),
        "passed_measurements": len(passed),
        "runner_status_counts": dict(sorted(status_counts.items())),
        "configs_with_valid_measurements": len(grouped),
        "summary_rows": len(rows),
    }
    (summary_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign_dir", type=Path)
    arguments = parser.parse_args()
    report = aggregate_campaign(arguments.campaign_dir.resolve())
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
