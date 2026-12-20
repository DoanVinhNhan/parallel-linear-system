#!/usr/bin/env python3
"""Run reproducible sequential, OpenMP, MPI and CUDA dot-product campaigns."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from aggregate import aggregate_campaign
from capture_environment import (
    capture_environment,
    git_source_status,
    sha256_file,
    write_environment,
)
from run import (
    append_jsonl,
    canonical_hash,
    existing_run_ids,
    git_value,
    read_json,
    require_fields,
    resolve_binary,
    utc_now,
    write_json_atomic,
)


SUPPORTED_GENERATOR = "periodic-positive-int-v1"
ALLOWED_BACKENDS = {"sequential", "openmp", "mpi", "cuda"}


def validate_dot_campaign_config(config: dict[str, Any]) -> None:
    require_fields(
        config,
        (
            "schema_version",
            "campaign_id",
            "provider",
            "environment_id",
            "result_class",
            "warmups",
            "repetitions",
            "input_generator",
            "binaries",
            "experiments",
        ),
        "dot-product campaign config",
    )
    if config["schema_version"] != 1:
        raise ValueError("only dot-product campaign schema_version 1 is supported")
    if config["result_class"] not in {"scratch", "verified"}:
        raise ValueError("result_class must be scratch or verified")
    if config["input_generator"] != SUPPORTED_GENERATOR:
        raise ValueError(f"input_generator must be {SUPPORTED_GENERATOR}")
    if not isinstance(config["warmups"], int) or config["warmups"] < 0:
        raise ValueError("warmups must be a nonnegative integer")
    if not isinstance(config["repetitions"], int) or config["repetitions"] < 1:
        raise ValueError("repetitions must be a positive integer")
    if not isinstance(config["experiments"], list) or not config["experiments"]:
        raise ValueError("experiments must be a nonempty array")
    binary_backends = set(config["binaries"])
    if not binary_backends or not binary_backends.issubset(ALLOWED_BACKENDS):
        raise ValueError(
            "binaries must define one or more supported dot-product backends"
        )
    mpi_launcher = config.get("mpi_launcher")
    if mpi_launcher is not None:
        if not isinstance(mpi_launcher, dict):
            raise ValueError("mpi_launcher must be an object")
        executable = mpi_launcher.get("executable", "mpiexec")
        process_flag = mpi_launcher.get("process_count_flag", "-n")
        extra_args = mpi_launcher.get("extra_args", [])
        if not isinstance(executable, str) or not executable:
            raise ValueError("mpi_launcher.executable must be a nonempty string")
        if not isinstance(process_flag, str) or not process_flag:
            raise ValueError(
                "mpi_launcher.process_count_flag must be a nonempty string"
            )
        if not isinstance(extra_args, list) or not all(
            isinstance(item, str) for item in extra_args
        ):
            raise ValueError("mpi_launcher.extra_args must be an array of strings")


def expand_dot_cases(config: dict[str, Any]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for experiment_index, experiment in enumerate(config["experiments"]):
        require_fields(
            experiment,
            ("vector_lengths", "backends"),
            f"dot-product experiment {experiment_index}",
        )
        accepted_statuses = experiment.get("accepted_statuses", ["success"])
        for n in experiment["vector_lengths"]:
            if not isinstance(n, int) or n < 1:
                raise ValueError("vector lengths must be positive integers")
            dataset_id = f"{config['input_generator']}-n{n}"
            for backend_spec in experiment["backends"]:
                backend = backend_spec["name"]
                if backend not in ALLOWED_BACKENDS:
                    raise ValueError(f"unsupported dot-product backend: {backend}")
                threads_values = backend_spec.get("threads", [1])
                ranks_values = (
                    backend_spec.get("ranks", [1]) if backend == "mpi" else [None]
                )
                threads_per_block_values = (
                    backend_spec.get("threads_per_block", [256])
                    if backend == "cuda"
                    else [None]
                )
                for threads in threads_values:
                    if not isinstance(threads, int) or threads < 1:
                        raise ValueError("thread counts must be positive integers")
                    if backend in {"sequential", "mpi", "cuda"} and threads != 1:
                        raise ValueError(
                            "sequential, MPI and CUDA dot-product cases use "
                            "one CPU thread"
                        )
                    for ranks in ranks_values:
                        if ranks is not None and (
                            not isinstance(ranks, int) or ranks < 1
                        ):
                            raise ValueError(
                                "MPI rank counts must be positive integers"
                            )
                        for threads_per_block in threads_per_block_values:
                            if threads_per_block is not None and (
                                not isinstance(threads_per_block, int)
                                or threads_per_block < 32
                                or threads_per_block > 1024
                                or threads_per_block & (threads_per_block - 1)
                            ):
                                raise ValueError(
                                    "CUDA threads per block must be a power of two "
                                    "between 32 and 1024"
                                )
                            case: dict[str, Any] = {
                                "dataset_id": dataset_id,
                                "solver": "dot_product",
                                "backend": backend,
                                "n": n,
                                "threads": threads,
                                "block_size": 0,
                                "input_generator": config["input_generator"],
                                "accepted_statuses": list(accepted_statuses),
                            }
                            if ranks is not None:
                                case["ranks"] = ranks
                            if threads_per_block is not None:
                                case["threads_per_block"] = threads_per_block
                            case["config_id"] = canonical_hash(case)[:16]
                            cases.append(case)

    unique: dict[str, dict[str, Any]] = {}
    for case in cases:
        config_id = case["config_id"]
        if config_id in unique and unique[config_id] != case:
            raise ValueError(f"config id collision: {config_id}")
        unique[config_id] = case
    return list(unique.values())


def dot_command(
    binary: Path,
    case: dict[str, Any],
    mpi_launcher: dict[str, Any] | None = None,
) -> list[str]:
    command = [
        str(binary),
        "--backend",
        case["backend"],
        "--n",
        str(case["n"]),
        "--threads",
        str(case["threads"]),
        "--dataset-id",
        case["dataset_id"],
    ]
    if case["backend"] == "mpi":
        launcher = mpi_launcher or {}
        command = [
            launcher.get("executable", "mpiexec"),
            *launcher.get("extra_args", []),
            launcher.get("process_count_flag", "-n"),
            str(case["ranks"]),
            *command,
        ]
    elif case["backend"] == "cuda":
        command.extend(
            ["--threads-per-block", str(case["threads_per_block"])]
        )
    return command


def parse_dot_result(stdout: str) -> dict[str, Any] | None:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    try:
        result = json.loads(lines[0])
    except json.JSONDecodeError:
        return None
    return result if isinstance(result, dict) else None


def run_dot_one(
    repo_root: Path,
    campaign_id: str,
    campaign_dir: Path,
    binary: Path,
    case: dict[str, Any],
    phase: str,
    repetition: int,
    mpi_launcher: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_id = f"{case['config_id']}-{phase}-{repetition:03d}"
    command = dot_command(binary, case, mpi_launcher)
    thread_environment = {
        "OMP_NUM_THREADS": str(case["threads"]),
        "OMP_DYNAMIC": "FALSE",
        "OMP_PROC_BIND": "close",
        "OMP_PLACES": "cores",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    environment = os.environ.copy()
    environment.update(thread_environment)

    started_at = utc_now()
    start = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    runner_wall_ms = (time.perf_counter() - start) * 1000.0

    logs_dir = campaign_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = logs_dir / f"{run_id}.stdout.log"
    stderr_path = logs_dir / f"{run_id}.stderr.log"
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")

    dot_result = parse_dot_result(completed.stdout)
    accepted = (
        dot_result is not None
        and dot_result.get("status") in case["accepted_statuses"]
    )
    expected_exit_code = (
        0 if dot_result is not None and dot_result.get("status") == "success" else 2
    )
    passed = accepted and completed.returncode == expected_exit_code
    if dot_result is None:
        failure_reason = "stdout did not contain exactly one JSON object"
    elif not accepted:
        failure_reason = (
            f"dot-product status {dot_result.get('status')} is not accepted"
        )
    elif completed.returncode != expected_exit_code:
        failure_reason = (
            f"process exited with code {completed.returncode}; "
            f"expected {expected_exit_code} for status {dot_result.get('status')}"
        )
    else:
        failure_reason = None

    return {
        "schema_version": 1,
        "campaign_id": campaign_id,
        "config_id": case["config_id"],
        "run_id": run_id,
        "phase": phase,
        "repetition": repetition,
        "started_at_utc": started_at,
        "runner_wall_ms": runner_wall_ms,
        "runner_status": "passed" if passed else "failed",
        "failure_reason": failure_reason,
        "exit_code": completed.returncode,
        "case": case,
        "data": {
            "input_generator": case["input_generator"],
            "vector_length": case["n"],
        },
        "command": command,
        "thread_environment": thread_environment,
        "stdout_log": str(stdout_path.relative_to(campaign_dir)),
        "stderr_log": str(stderr_path.relative_to(campaign_dir)),
        "solver_result": dot_result,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-configs", type=int)
    arguments = parser.parse_args()

    config_path = arguments.config.resolve()
    repo_root = Path(__file__).resolve().parents[2]
    config = read_json(config_path)
    validate_dot_campaign_config(config)
    mpi_launcher = config.get("mpi_launcher")

    commit = git_value(repo_root, ["rev-parse", "HEAD"])
    source_status = git_source_status(repo_root)
    if source_status.get("status") != "available":
        raise ValueError("cannot determine source worktree status")
    dirty = bool(source_status.get("output", "").strip())
    required_commit = config.get("required_commit")
    if required_commit is not None and required_commit != commit:
        raise ValueError(
            f"campaign requires commit {required_commit}, current commit is {commit}"
        )
    if config.get("require_clean_worktree", False) and dirty:
        raise ValueError("campaign requires a clean worktree")
    if config["result_class"] == "verified" and dirty:
        raise ValueError("verified results require a clean worktree")

    binaries = {
        name: resolve_binary(repo_root, value)
        for name, value in config["binaries"].items()
    }
    cases = expand_dot_cases(config)
    missing_binaries = sorted({case["backend"] for case in cases} - set(binaries))
    if missing_binaries:
        raise ValueError(
            "campaign has no binary for backend(s): " + ", ".join(missing_binaries)
        )
    if arguments.max_configs is not None:
        if arguments.max_configs < 1:
            raise ValueError("--max-configs must be positive")
        cases = cases[: arguments.max_configs]

    source_label = commit if not dirty else f"{commit[:12]}-dirty"
    campaign_dir = (
        repo_root
        / "results"
        / config["result_class"]
        / config["provider"]
        / config["environment_id"]
        / source_label
        / config["campaign_id"]
    )
    if campaign_dir.exists() and not arguments.resume:
        raise ValueError(
            f"campaign directory already exists; use --resume: {campaign_dir}"
        )
    campaign_dir.mkdir(parents=True, exist_ok=True)

    config_hash = sha256_file(config_path)
    campaign_record = {
        "schema_version": 1,
        "workload": "dot_product",
        "campaign_id": config["campaign_id"],
        "created_at_utc": utc_now(),
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "source_commit": commit,
        "source_dirty": dirty,
        "result_class": config["result_class"],
        "input_generator": config["input_generator"],
        "warmups": config["warmups"],
        "repetitions": config["repetitions"],
        "mpi_launcher": mpi_launcher,
        "cases": cases,
    }
    campaign_path = campaign_dir / "campaign.json"
    if campaign_path.exists():
        previous = read_json(campaign_path)
        if previous.get("config_sha256") != config_hash:
            raise ValueError("cannot resume: campaign config checksum changed")
    else:
        write_json_atomic(campaign_path, campaign_record)

    environment_path = campaign_dir / "environment.json"
    if not environment_path.exists():
        write_environment(
            environment_path,
            capture_environment(
                repo_root,
                config["provider"],
                config["environment_id"],
                binaries,
                list(config.get("build_presets", [])),
            ),
        )
    (campaign_dir / "input-spec.sha256").write_text(
        f"{canonical_hash({'input_generator': config['input_generator']})}  "
        f"{config['input_generator']}\n",
        encoding="utf-8",
    )

    print(f"campaign_dir={campaign_dir}")
    print(
        f"configs={len(cases)} warmups={config['warmups']} "
        f"repetitions={config['repetitions']}"
    )
    if arguments.dry_run:
        return 0

    raw_path = campaign_dir / "raw.jsonl"
    completed_ids = existing_run_ids(raw_path)
    try:
        for case_index, case in enumerate(cases, start=1):
            print(
                f"[{case_index}/{len(cases)}] n={case['n']} "
                f"{case['backend']} t={case['threads']} "
                f"ranks={case.get('ranks', '-')} "
                f"tpb={case.get('threads_per_block', '-')}",
                flush=True,
            )
            for phase, count in (
                ("warmup", config["warmups"]),
                ("measurement", config["repetitions"]),
            ):
                for repetition in range(count):
                    run_id = f"{case['config_id']}-{phase}-{repetition:03d}"
                    if run_id in completed_ids:
                        continue
                    record = run_dot_one(
                        repo_root,
                        config["campaign_id"],
                        campaign_dir,
                        binaries[case["backend"]],
                        case,
                        phase,
                        repetition,
                        mpi_launcher,
                    )
                    append_jsonl(raw_path, record)
                    completed_ids.add(run_id)
                    print(
                        f"  {phase} {repetition + 1}/{count}: "
                        f"{record['runner_status']}",
                        flush=True,
                    )
    except KeyboardInterrupt:
        aggregate_campaign(campaign_dir)
        print("campaign interrupted; completed records were preserved", file=sys.stderr)
        return 130

    report = aggregate_campaign(campaign_dir)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["runner_status_counts"].get("failed", 0) == 0 else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"dot-product benchmark runner: {error}", file=sys.stderr)
        raise SystemExit(1)
