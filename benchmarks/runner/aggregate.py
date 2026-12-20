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


METRICS = (
    "solve_ms",
    "operation_ms",
    "allocation_ms",
    "h2d_ms",
    "d2h_ms",
    "scalar_sync_ms",
    "communication_ms",
    "io_ms",
    "validation_ms",
    "total_ms",
)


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
        "ranks",
        "threads_per_block",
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
            "ranks": case.get("ranks", ""),
            "threads_per_block": case.get("threads_per_block", ""),
            "block_size": case["block_size"],
            "valid_runs": len(items),
        }
        for metric in METRICS:
            values = [
                float(item["solver_result"][metric])
                for item in items
                if metric in item["solver_result"]
            ]
            if not values:
                for suffix in ("median", "min", "max", "q1", "q3"):
                    row[f"{metric}_{suffix}"] = ""
                continue
            row[f"{metric}_median"] = statistics.median(values)
            row[f"{metric}_min"] = min(values)
            row[f"{metric}_max"] = max(values)
            row[f"{metric}_q1"] = percentile(values, 0.25)
            row[f"{metric}_q3"] = percentile(values, 0.75)
        rows.append(row)

    with (summary_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    baselines = {
        (row["dataset_id"], row["solver"], row["block_size"]): row
        for row in rows
        if row["backend"] == "sequential"
    }
    speedup_fields = [
        "dataset_id",
        "solver",
        "backend",
        "threads",
        "ranks",
        "threads_per_block",
        "block_size",
        "valid_runs",
        "sequential_solve_ms_median",
        "parallel_solve_ms_median",
        "solve_speedup",
        "sequential_operation_ms_median",
        "parallel_operation_ms_median",
        "operation_speedup",
        "sequential_total_ms_median",
        "parallel_total_ms_median",
        "total_speedup",
        "parallel_units",
        "solve_efficiency",
    ]
    speedup_rows: list[dict[str, Any]] = []
    for row in rows:
        if row["backend"] == "sequential":
            continue
        key = (row["dataset_id"], row["solver"], row["block_size"])
        baseline = baselines.get(key)
        if baseline is None:
            continue
        parallel_units = (
            row["ranks"]
            if row["backend"] == "mpi"
            else row["threads"] if row["backend"] == "openmp" else None
        )
        solve_speedup = (
            baseline["solve_ms_median"] / row["solve_ms_median"]
        )
        sequential_operation_ms = baseline["operation_ms_median"]
        parallel_operation_ms = row["operation_ms_median"]
        operation_speedup = (
            sequential_operation_ms / parallel_operation_ms
            if sequential_operation_ms != "" and parallel_operation_ms != ""
            else ""
        )
        speedup_rows.append(
            {
                "dataset_id": row["dataset_id"],
                "solver": row["solver"],
                "backend": row["backend"],
                "threads": row["threads"],
                "ranks": row["ranks"],
                "threads_per_block": row["threads_per_block"],
                "block_size": row["block_size"],
                "valid_runs": min(row["valid_runs"], baseline["valid_runs"]),
                "sequential_solve_ms_median": baseline["solve_ms_median"],
                "parallel_solve_ms_median": row["solve_ms_median"],
                "solve_speedup": solve_speedup,
                "sequential_operation_ms_median": sequential_operation_ms,
                "parallel_operation_ms_median": parallel_operation_ms,
                "operation_speedup": operation_speedup,
                "sequential_total_ms_median": baseline["total_ms_median"],
                "parallel_total_ms_median": row["total_ms_median"],
                "total_speedup": baseline["total_ms_median"]
                / row["total_ms_median"],
                "parallel_units": parallel_units or "",
                "solve_efficiency": (
                    solve_speedup / parallel_units
                    if parallel_units is not None
                    else ""
                ),
            }
        )
    speedup_rows.sort(
        key=lambda row: (
            row["solver"],
            row["dataset_id"],
            row["threads"],
            str(row["ranks"]),
            str(row["threads_per_block"]),
        )
    )
    with (summary_dir / "speedup.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=speedup_fields, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(speedup_rows)

    scaling_fields = [
        "dataset_id",
        "solver",
        "backend",
        "threads",
        "ranks",
        "threads_per_block",
        "block_size",
        "valid_runs",
        "baseline_solve_ms_median",
        "parallel_solve_ms_median",
        "solve_scaling_speedup",
        "baseline_total_ms_median",
        "parallel_total_ms_median",
        "total_scaling_speedup",
        "parallel_units",
        "solve_scaling_efficiency",
    ]

    def row_parallel_units(row: dict[str, Any]) -> int | None:
        if row["backend"] == "openmp":
            return int(row["threads"])
        if row["backend"] == "mpi" and row["ranks"] != "":
            return int(row["ranks"])
        return None

    scaling_baselines: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        units = row_parallel_units(row)
        if units != 1:
            continue
        key = (
            row["dataset_id"],
            row["solver"],
            row["backend"],
            row["block_size"],
            row["threads_per_block"],
        )
        scaling_baselines[key] = row

    scaling_rows: list[dict[str, Any]] = []
    for row in rows:
        units = row_parallel_units(row)
        if units is None:
            continue
        key = (
            row["dataset_id"],
            row["solver"],
            row["backend"],
            row["block_size"],
            row["threads_per_block"],
        )
        baseline = scaling_baselines.get(key)
        if baseline is None:
            continue
        solve_scaling_speedup = (
            baseline["solve_ms_median"] / row["solve_ms_median"]
        )
        scaling_rows.append(
            {
                "dataset_id": row["dataset_id"],
                "solver": row["solver"],
                "backend": row["backend"],
                "threads": row["threads"],
                "ranks": row["ranks"],
                "threads_per_block": row["threads_per_block"],
                "block_size": row["block_size"],
                "valid_runs": min(row["valid_runs"], baseline["valid_runs"]),
                "baseline_solve_ms_median": baseline["solve_ms_median"],
                "parallel_solve_ms_median": row["solve_ms_median"],
                "solve_scaling_speedup": solve_scaling_speedup,
                "baseline_total_ms_median": baseline["total_ms_median"],
                "parallel_total_ms_median": row["total_ms_median"],
                "total_scaling_speedup": baseline["total_ms_median"]
                / row["total_ms_median"],
                "parallel_units": units,
                "solve_scaling_efficiency": solve_scaling_speedup / units,
            }
        )
    scaling_rows.sort(
        key=lambda row: (
            row["backend"],
            row["solver"],
            row["dataset_id"],
            row["block_size"],
            row["parallel_units"],
        )
    )
    with (summary_dir / "scaling.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=scaling_fields, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(scaling_rows)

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
        "speedup_rows": len(speedup_rows),
        "scaling_rows": len(scaling_rows),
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
