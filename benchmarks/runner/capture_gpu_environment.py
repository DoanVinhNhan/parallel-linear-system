#!/usr/bin/env python3
"""Capture and validate a privacy-safe single-GPU environment record."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from typing import Any

from capture_environment import (
    ALLOWED_THREAD_VARIABLES,
    first_line,
    git_source_status,
    run_command,
    utc_now,
    write_environment,
)


GPU_QUERY_FIELDS = (
    "name",
    "memory.total",
    "driver_version",
    "compute_cap",
)


def parse_gpu_query(result: dict[str, Any]) -> list[dict[str, str]]:
    if result.get("status") != "available":
        return []

    records: list[dict[str, str]] = []
    for line in result.get("output", "").splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != len(GPU_QUERY_FIELDS):
            continue
        records.append(dict(zip(GPU_QUERY_FIELDS, values, strict=True)))
    return records


def capture(
    repo_root: Path,
    environment_id: str,
    starting_credits: float,
    hourly_rate: float,
    expected_gpu_model: str,
    expected_compute_capability: str,
    cmake_cuda_architectures: int,
) -> tuple[dict[str, Any], list[str]]:
    gpu_query = run_command(
        [
            "nvidia-smi",
            "--query-gpu=" + ",".join(GPU_QUERY_FIELDS),
            "--format=csv,noheader,nounits",
        ],
        repo_root,
    )
    gpus = parse_gpu_query(gpu_query)
    git_commit = run_command(["git", "rev-parse", "HEAD"], repo_root)
    git_branch = run_command(["git", "branch", "--show-current"], repo_root)
    git_status = git_source_status(repo_root)
    lscpu = run_command(["lscpu", "--json"], repo_root)
    memory = run_command(["free", "--bytes"], repo_root)

    failures: list[str] = []
    if gpu_query.get("status") != "available":
        failures.append("nvidia-smi GPU query is unavailable")
    if len(gpus) != 1:
        failures.append(f"expected exactly one visible GPU, found {len(gpus)}")
    elif expected_gpu_model not in gpus[0]["name"]:
        failures.append(
            f"expected GPU model containing {expected_gpu_model!r}, "
            f"found {gpus[0]['name']}"
        )
    elif gpus[0]["compute_cap"] != expected_compute_capability:
        failures.append(
            f"expected compute capability {expected_compute_capability}, "
            f"found {gpus[0]['compute_cap']}"
        )

    required_tools = {
        "cxx": first_line(run_command(["g++", "--version"], repo_root)),
        "cmake": first_line(run_command(["cmake", "--version"], repo_root)),
        "ninja": first_line(run_command(["ninja", "--version"], repo_root)),
        "nvcc": run_command(["nvcc", "--version"], repo_root),
        "compute_sanitizer": first_line(
            run_command(["compute-sanitizer", "--version"], repo_root)
        ),
    }
    for name, result in required_tools.items():
        if result.get("status") != "available":
            failures.append(f"required tool is unavailable: {name}")

    source_dirty = bool(git_status.get("output", "").strip())
    if source_dirty:
        failures.append("source worktree is not clean")

    record = {
        "schema_version": 1,
        "captured_at_utc": utc_now(),
        "capture_status": "failed" if failures else "passed",
        "evidence_level": "measured",
        "provider": "lightning-ai",
        "environment_id": environment_id,
        "platform": "Studio",
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "lscpu": lscpu,
            "memory": memory,
        },
        "accelerator": {
            "expected_gpu_count": 1,
            "expected_gpu_model": expected_gpu_model,
            "expected_compute_capability": expected_compute_capability,
            "cmake_cuda_architectures": cmake_cuda_architectures,
            "query": gpu_query,
            "gpus": gpus,
        },
        "toolchain": required_tools,
        "thread_environment": {
            name: os.environ.get(name)
            for name in (*ALLOWED_THREAD_VARIABLES, "CUDA_VISIBLE_DEVICES")
        },
        "git": {
            "commit": git_commit.get("output"),
            "branch": git_branch.get("output"),
            "dirty": source_dirty,
            "status_entry_count": len(
                [line for line in git_status.get("output", "").splitlines() if line]
            ),
        },
        "billing": {
            "starting_credits_user_observed": starting_credits,
            "listed_credits_per_hour_user_observed": hourly_rate,
            "hard_stop_balance_credits": 5.0,
        },
        "build": {
            "presets": [],
            "status": "not_started",
        },
        "preflight": {
            "status": "failed" if failures else "passed",
            "failures": failures,
        },
        "privacy": {
            "environment_allowlist": [
                *ALLOWED_THREAD_VARIABLES,
                "CUDA_VISIBLE_DEVICES",
            ],
            "excluded": [
                "account identifiers",
                "access tokens",
                "SSH key material",
                "GPU UUID",
                "unlisted environment variables",
            ],
        },
    }
    return record, failures


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture and validate a Lightning AI single-GPU environment"
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--starting-credits", type=float, required=True)
    parser.add_argument("--hourly-rate", type=float, required=True)
    parser.add_argument("--expected-gpu-model", default="NVIDIA L4")
    parser.add_argument("--expected-compute-capability", default="8.9")
    parser.add_argument("--cmake-cuda-architectures", type=int, default=89)
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    repo_root = arguments.repo_root.resolve()
    output = arguments.output
    if not output.is_absolute():
        output = repo_root / output

    record, failures = capture(
        repo_root,
        arguments.environment_id,
        arguments.starting_credits,
        arguments.hourly_rate,
        arguments.expected_gpu_model,
        arguments.expected_compute_capability,
        arguments.cmake_cuda_architectures,
    )
    write_environment(output, record)
    print(json.dumps({"output": str(output), "preflight": record["preflight"]}))
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
