#!/usr/bin/env python3
"""Capture and validate a privacy-safe Lightning MPI CPU environment."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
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


def parse_lscpu(result: dict[str, Any]) -> dict[str, Any]:
    """Extract the topology fields used by the MPI activation gate."""
    if result.get("status") != "available":
        return {}
    try:
        document = json.loads(result.get("output", ""))
    except json.JSONDecodeError:
        return {}
    entries = document.get("lscpu")
    if not isinstance(entries, list):
        return {}

    values: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        field = entry.get("field")
        data = entry.get("data")
        if isinstance(field, str) and isinstance(data, str):
            values[field.rstrip(":")] = data.strip()

    def integer(name: str) -> int | None:
        try:
            return int(values[name])
        except (KeyError, ValueError):
            return None

    logical_cpus = integer("CPU(s)")
    cores_per_socket = integer("Core(s) per socket")
    sockets = integer("Socket(s)")
    threads_per_core = integer("Thread(s) per core")
    physical_cores = (
        cores_per_socket * sockets
        if cores_per_socket is not None and sockets is not None
        else None
    )
    return {
        "architecture": values.get("Architecture"),
        "cpu_model": values.get("Model name"),
        "logical_cpus": logical_cpus,
        "physical_cores": physical_cores,
        "sockets": sockets,
        "cores_per_socket": cores_per_socket,
        "threads_per_core": threads_per_core,
        "numa_nodes": integer("NUMA node(s)"),
    }


def select_profile(topology: dict[str, Any]) -> str | None:
    physical_cores = topology.get("physical_cores")
    logical_cpus = topology.get("logical_cpus")
    threads_per_core = topology.get("threads_per_core")
    if physical_cores == 8 and logical_cpus == 16 and threads_per_core == 2:
        return "physical-8-smt-16"
    if physical_cores == 16 and logical_cpus == 16 and threads_per_core == 1:
        return "physical-16"
    if physical_cores == 16 and logical_cpus == 32 and threads_per_core == 2:
        return "physical-16-smt-32"
    if physical_cores == 32 and logical_cpus == 32 and threads_per_core == 1:
        return "physical-32"
    if physical_cores == 48 and logical_cpus == 96 and threads_per_core == 2:
        return "physical-48-smt-96"
    if physical_cores == 96 and logical_cpus == 96 and threads_per_core == 1:
        return "physical-96"
    return None


def redact_mpi_process_prefix(result: dict[str, Any]) -> dict[str, Any]:
    """Remove the Open MPI host/PID prefix from captured probe output."""
    sanitized = dict(result)
    output = sanitized.get("output")
    if isinstance(output, str):
        sanitized["output"] = re.sub(
            r"\[[^\]\n]+:\d+\]", "[redacted-host]", output
        )
    return sanitized


def capture(
    repo_root: Path,
    environment_id: str,
    starting_credits: float,
    hourly_rate: float,
    hard_stop_balance: float,
    expected_logical_cpus: int,
) -> tuple[dict[str, Any], list[str]]:
    lscpu = run_command(["lscpu", "--json"], repo_root)
    topology = parse_lscpu(lscpu)
    profile = select_profile(topology)
    memory = run_command(["free", "--bytes"], repo_root)
    numa = run_command(["numactl", "--hardware"], repo_root)
    git_commit = run_command(["git", "rev-parse", "HEAD"], repo_root)
    git_branch = run_command(["git", "branch", "--show-current"], repo_root)
    git_status = git_source_status(repo_root)

    required_tools = {
        "cxx": first_line(run_command(["g++", "--version"], repo_root)),
        "cmake": first_line(run_command(["cmake", "--version"], repo_root)),
        "ninja": first_line(run_command(["ninja", "--version"], repo_root)),
        "mpicxx": first_line(run_command(["mpicxx", "--version"], repo_root)),
        "mpiexec": first_line(run_command(["mpiexec", "--version"], repo_root)),
        "openmpi": first_line(run_command(["ompi_info", "--version"], repo_root)),
    }

    failures: list[str] = []
    if not topology:
        failures.append("cannot parse CPU topology from lscpu --json")
    elif topology.get("logical_cpus") != expected_logical_cpus:
        failures.append(
            f"expected {expected_logical_cpus} logical CPUs, "
            f"found {topology.get('logical_cpus')}"
        )
    if profile is None:
        failures.append(
            "unsupported topology: expected 8, 16, or 48 physical cores with "
            "SMT, or 16, 32, or 96 physical cores without SMT"
        )
    if numa.get("status") != "available":
        failures.append("numactl topology is unavailable")
    for name, result in required_tools.items():
        if result.get("status") != "available":
            failures.append(f"required tool is unavailable: {name}")

    source_dirty = bool(git_status.get("output", "").strip())
    if source_dirty:
        failures.append("source worktree is not clean")

    binding_probe: dict[str, Any] = {
        "status": "not_run",
        "reason": "topology gate did not pass",
    }
    capacity_probe: dict[str, Any] = {
        "status": "not_run",
        "reason": "topology gate did not pass",
    }
    smt_probe: dict[str, Any] = {
        "status": "not_applicable",
        "reason": "the selected profile does not use SMT",
    }
    physical_cores = topology.get("physical_cores")
    if profile is not None and isinstance(physical_cores, int):
        binding_probe = redact_mpi_process_prefix(
            run_command(
                [
                    "mpiexec",
                    "--bind-to",
                    "core",
                    "--map-by",
                    "core",
                    "--report-bindings",
                    "-n",
                    "4",
                    "/bin/true",
                ],
                repo_root,
            )
        )
        capacity_probe = redact_mpi_process_prefix(
            run_command(
                [
                    "mpiexec",
                    "--bind-to",
                    "core",
                    "--map-by",
                    "core",
                    "-n",
                    str(physical_cores),
                    "/bin/true",
                ],
                repo_root,
            )
        )
        if binding_probe.get("status") != "available":
            failures.append("MPI core-binding probe failed")
        if capacity_probe.get("status") != "available":
            failures.append("MPI physical-core capacity probe failed")

        if topology.get("threads_per_core") == 2:
            logical_cpus = topology["logical_cpus"]
            smt_probe = redact_mpi_process_prefix(
                run_command(
                    [
                        "mpiexec",
                        "--use-hwthread-cpus",
                        "--bind-to",
                        "hwthread",
                        "--map-by",
                        "hwthread",
                        "-n",
                        str(logical_cpus),
                        "/bin/true",
                    ],
                    repo_root,
                )
            )

    status = "failed" if failures else "passed"
    record = {
        "schema_version": 1,
        "captured_at_utc": utc_now(),
        "capture_status": status,
        "evidence_level": "measured",
        "provider": "lightning-ai",
        "platform": "Studio",
        "environment_id": environment_id,
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "logical_cpus_from_python": os.cpu_count(),
            "topology": topology,
            "lscpu": lscpu,
            "numa": numa,
            "memory": memory,
        },
        "mpi": {
            "profile": profile,
            "binding_policy": "one rank per physical core",
            "binding_probe": binding_probe,
            "physical_core_capacity_probe": capacity_probe,
            "smt_capacity_probe": smt_probe,
        },
        "toolchain": required_tools,
        "thread_environment": {
            name: os.environ.get(name) for name in ALLOWED_THREAD_VARIABLES
        },
        "git": {
            "commit": git_commit.get("output"),
            "branch": git_branch.get("output"),
            "dirty": source_dirty,
            "status_entry_count": len(
                [
                    line
                    for line in git_status.get("output", "").splitlines()
                    if line
                ]
            ),
        },
        "billing": {
            "starting_credits_user_observed": starting_credits,
            "listed_credits_per_hour_user_observed": hourly_rate,
            "hard_stop_balance_credits": hard_stop_balance,
        },
        "build": {
            "presets": [
                "cpu-sequential-native-release",
                "cpu-mpi-debug",
                "cpu-mpi-native-release",
            ],
            "status": "not_started",
        },
        "preflight": {
            "status": status,
            "expected_logical_cpus": expected_logical_cpus,
            "selected_profile": profile,
            "failures": failures,
        },
        "privacy": {
            "environment_allowlist": list(ALLOWED_THREAD_VARIABLES),
            "excluded": [
                "account identifiers",
                "access tokens",
                "SSH key material",
                "host name",
                "unlisted environment variables",
            ],
        },
    }
    return record, failures


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture and validate a Lightning AI MPI CPU environment"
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
    parser.add_argument("--hard-stop-balance", type=float, default=5.0)
    parser.add_argument("--expected-logical-cpus", type=int, default=32)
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
        arguments.hard_stop_balance,
        arguments.expected_logical_cpus,
    )
    write_environment(output, record)
    print(json.dumps({"output": str(output), "preflight": record["preflight"]}))
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
