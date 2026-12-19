#!/usr/bin/env python3
"""Run reproducible CPU/MPI/CUDA benchmark campaigns and preserve every result."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from aggregate import aggregate_campaign
from capture_environment import (
    capture_environment,
    git_source_status,
    sha256_file,
    write_environment,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON file {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


def require_fields(value: dict[str, Any], fields: Iterable[str], label: str) -> None:
    missing = [field for field in fields if field not in value]
    if missing:
        raise ValueError(f"{label} is missing required fields: {', '.join(missing)}")


def validate_campaign_config(config: dict[str, Any]) -> None:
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
            "dataset_manifest",
            "binaries",
            "experiments",
        ),
        "campaign config",
    )
    if config["schema_version"] != 1:
        raise ValueError("only campaign schema_version 1 is supported")
    if config["result_class"] not in {"scratch", "verified"}:
        raise ValueError("result_class must be scratch or verified")
    if not isinstance(config["warmups"], int) or config["warmups"] < 0:
        raise ValueError("warmups must be a nonnegative integer")
    if not isinstance(config["repetitions"], int) or config["repetitions"] < 1:
        raise ValueError("repetitions must be a positive integer")
    if not isinstance(config["experiments"], list) or not config["experiments"]:
        raise ValueError("experiments must be a nonempty array")
    allowed_backends = {"sequential", "openmp", "mpi", "cuda"}
    binary_backends = set(config["binaries"])
    if not binary_backends or not binary_backends.issubset(allowed_backends):
        raise ValueError(
            "binaries must define one or more of sequential, openmp, mpi, and cuda"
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


def git_value(repo_root: Path, arguments: list[str]) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def resolve_binary(repo_root: Path, value: str) -> Path:
    path = (repo_root / value).resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"benchmark binary is missing or not executable: {path}")
    return path


def copy_and_hash(source: Any, destination: Any) -> str:
    digest = hashlib.sha256()
    while True:
        chunk = source.read(1024 * 1024)
        if not chunk:
            break
        destination.write(chunk)
        digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected_sha256: str, expected_bytes: int) -> None:
    if not path.is_file():
        raise ValueError(f"required data file is missing: {path}")
    if path.stat().st_size != expected_bytes:
        raise ValueError(
            f"unexpected size for {path}: expected {expected_bytes}, "
            f"got {path.stat().st_size}"
        )
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"checksum mismatch for {path}: expected {expected_sha256}, got {actual}"
        )


def prepare_dataset(repo_root: Path, dataset_id: str) -> dict[str, Any]:
    source_dir = (
        repo_root / "data" / "external" / "suitesparse" / "normalized" / dataset_id
    )
    metadata_path = source_dir / "metadata.json"
    metadata = read_json(metadata_path)
    if metadata.get("dataset_id") != dataset_id:
        raise ValueError(f"dataset id mismatch in {metadata_path}")

    files = metadata["files"]
    matrix_metadata = files["A"]
    compressed_matrix = source_dir / matrix_metadata["path"]
    verify_file(
        compressed_matrix,
        matrix_metadata["compressed_sha256"],
        matrix_metadata["compressed_bytes"],
    )
    for name in ("b", "x0", "x_ref"):
        item = files[name]
        verify_file(source_dir / item["path"], item["sha256"], item["bytes"])

    cache_dir = repo_root / "data" / "cache" / dataset_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = cache_dir / "A.f64le.bin"
    matrix_is_valid = (
        matrix_path.is_file()
        and matrix_path.stat().st_size == matrix_metadata["logical_bytes"]
        and sha256_file(matrix_path) == matrix_metadata["logical_sha256"]
    )
    if not matrix_is_valid:
        temporary = matrix_path.with_suffix(".bin.tmp")
        try:
            with gzip.open(compressed_matrix, "rb") as source, temporary.open("wb") as target:
                actual_sha256 = copy_and_hash(source, target)
            if temporary.stat().st_size != matrix_metadata["logical_bytes"]:
                raise ValueError(f"materialized matrix has the wrong size: {temporary}")
            if actual_sha256 != matrix_metadata["logical_sha256"]:
                raise ValueError(f"materialized matrix checksum mismatch: {temporary}")
            temporary.replace(matrix_path)
        finally:
            temporary.unlink(missing_ok=True)

    return {
        "dataset_id": dataset_id,
        "n": int(metadata["matrix"]["n"]),
        "matrix": matrix_path,
        "rhs": source_dir / files["b"]["path"],
        "x0": source_dir / files["x0"]["path"],
        "x_ref": source_dir / files["x_ref"]["path"],
        "matrix_sha256": matrix_metadata["logical_sha256"],
        "metadata": metadata_path,
    }


def expand_cases(config: dict[str, Any]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    defaults = config.get("solver_defaults", {})
    for experiment_index, experiment in enumerate(config["experiments"]):
        require_fields(
            experiment,
            ("dataset_ids", "solvers", "backends"),
            f"experiment {experiment_index}",
        )
        block_sizes = experiment.get("block_sizes", [64])
        accepted_statuses = experiment.get("accepted_statuses", ["success"])
        for dataset_id in experiment["dataset_ids"]:
            for solver in experiment["solvers"]:
                solver_config = {
                    "relative_tolerance": 1.0e-10,
                    "max_iterations": 10000,
                    "check_every": 10,
                    **defaults.get(solver, {}),
                    **experiment.get("solver_config", {}),
                }
                for backend_spec in experiment["backends"]:
                    backend = backend_spec["name"]
                    if backend not in {"sequential", "openmp", "mpi", "cuda"}:
                        raise ValueError(f"unsupported backend: {backend}")
                    threads_values = backend_spec.get("threads", [1])
                    ranks_values = (
                        backend_spec.get("ranks", [1])
                        if backend == "mpi"
                        else [None]
                    )
                    threads_per_block_values = (
                        backend_spec.get("threads_per_block", [256])
                        if backend == "cuda"
                        else [None]
                    )
                    for threads in threads_values:
                        if backend == "sequential" and threads != 1:
                            raise ValueError("sequential cases must use exactly one thread")
                        if backend == "cuda" and threads != 1:
                            raise ValueError("CUDA cases must use exactly one host thread")
                        if backend == "mpi" and threads != 1:
                            raise ValueError("MPI cases must use one CPU thread per rank")
                        for ranks in ranks_values:
                            if ranks is not None and (
                                not isinstance(ranks, int) or ranks < 1
                            ):
                                raise ValueError("MPI rank counts must be positive integers")
                            for threads_per_block in threads_per_block_values:
                                for block_size in block_sizes:
                                    case = {
                                        "dataset_id": dataset_id,
                                        "solver": solver,
                                        "backend": backend,
                                        "threads": int(threads),
                                        "block_size": int(block_size),
                                        **solver_config,
                                        "accepted_statuses": list(accepted_statuses),
                                    }
                                    if ranks is not None:
                                        case["ranks"] = int(ranks)
                                    if threads_per_block is not None:
                                        case["threads_per_block"] = int(
                                            threads_per_block
                                        )
                                    case["config_id"] = canonical_hash(case)[:16]
                                    cases.append(case)

    unique: dict[str, dict[str, Any]] = {}
    for case in cases:
        config_id = case["config_id"]
        if config_id in unique and unique[config_id] != case:
            raise ValueError(f"config id collision: {config_id}")
        unique[config_id] = case
    return list(unique.values())


def solver_command(
    binary: Path,
    dataset: dict[str, Any],
    case: dict[str, Any],
    mpi_launcher: dict[str, Any] | None = None,
) -> list[str]:
    command = [
        str(binary),
        "--solver",
        case["solver"],
        "--backend",
        case["backend"],
        "--n",
        str(dataset["n"]),
        "--matrix",
        str(dataset["matrix"]),
        "--rhs",
        str(dataset["rhs"]),
        "--x0",
        str(dataset["x0"]),
        "--x-ref",
        str(dataset["x_ref"]),
        "--dataset-id",
        case["dataset_id"],
        "--tol",
        str(case["relative_tolerance"]),
        "--max-iters",
        str(case["max_iterations"]),
        "--check-every",
        str(case["check_every"]),
        "--block-size",
        str(case["block_size"]),
        "--threads",
        str(case["threads"]),
    ]
    if "threads_per_block" in case:
        command.extend(
            ["--threads-per-block", str(case["threads_per_block"])]
        )
    if case["backend"] == "mpi":
        launcher = mpi_launcher or {}
        executable = launcher.get("executable", "mpiexec")
        process_flag = launcher.get("process_count_flag", "-n")
        extra_args = launcher.get("extra_args", [])
        command = [
            executable,
            *extra_args,
            process_flag,
            str(case["ranks"]),
            *command,
        ]
    return command


def parse_solver_result(stdout: str) -> dict[str, Any] | None:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    try:
        result = json.loads(lines[0])
    except json.JSONDecodeError:
        return None
    return result if isinstance(result, dict) else None


def run_one(
    repo_root: Path,
    campaign_id: str,
    campaign_dir: Path,
    binary: Path,
    dataset: dict[str, Any],
    case: dict[str, Any],
    phase: str,
    repetition: int,
    mpi_launcher: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_id = f"{case['config_id']}-{phase}-{repetition:03d}"
    command = solver_command(binary, dataset, case, mpi_launcher)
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

    solver_result = parse_solver_result(completed.stdout)
    accepted = (
        solver_result is not None
        and solver_result.get("status") in case["accepted_statuses"]
    )
    expected_exit_code = (
        0 if solver_result is not None and solver_result.get("status") == "success" else 2
    )
    runner_status = (
        "passed"
        if accepted and completed.returncode == expected_exit_code
        else "failed"
    )
    if solver_result is None:
        failure_reason = "stdout did not contain exactly one JSON object"
    elif not accepted:
        failure_reason = (
            f"solver status {solver_result.get('status')} is not accepted"
        )
    elif completed.returncode != expected_exit_code:
        failure_reason = (
            f"process exited with code {completed.returncode}; "
            f"expected {expected_exit_code} for status {solver_result.get('status')}"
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
        "runner_status": runner_status,
        "failure_reason": failure_reason,
        "exit_code": completed.returncode,
        "case": case,
        "data": {
            "matrix_sha256": dataset["matrix_sha256"],
            "metadata": str(dataset["metadata"]),
        },
        "command": command,
        "thread_environment": thread_environment,
        "stdout_log": str(stdout_path.relative_to(campaign_dir)),
        "stderr_log": str(stderr_path.relative_to(campaign_dir)),
        "solver_result": solver_result,
    }


def existing_run_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {error}") from error
            ids.add(record["run_id"])
    return ids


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
    validate_campaign_config(config)
    mpi_launcher = config.get("mpi_launcher")

    commit = git_value(repo_root, ["rev-parse", "HEAD"])
    source_status = git_source_status(repo_root)
    if source_status.get("status") != "available":
        raise ValueError(
            "cannot determine source worktree status: "
            f"{source_status.get('reason') or source_status.get('output')}"
        )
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
    cases = expand_cases(config)
    missing_binaries = sorted(
        {case["backend"] for case in cases} - set(binaries)
    )
    if missing_binaries:
        raise ValueError(
            "campaign has no binary for backend(s): "
            + ", ".join(missing_binaries)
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
        "campaign_id": config["campaign_id"],
        "created_at_utc": utc_now(),
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "source_commit": commit,
        "source_dirty": dirty,
        "result_class": config["result_class"],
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
        environment = capture_environment(
            repo_root,
            config["provider"],
            config["environment_id"],
            binaries,
            list(config.get("build_presets", [])),
        )
        write_environment(environment_path, environment)

    manifest_path = (repo_root / config["dataset_manifest"]).resolve()
    manifest_sha256 = sha256_file(manifest_path)
    (campaign_dir / "manifest.sha256").write_text(
        f"{manifest_sha256}  {manifest_path}\n", encoding="utf-8"
    )

    datasets: dict[str, dict[str, Any]] = {}
    for dataset_id in sorted({case["dataset_id"] for case in cases}):
        datasets[dataset_id] = prepare_dataset(repo_root, dataset_id)

    print(f"campaign_dir={campaign_dir}")
    print(f"configs={len(cases)} warmups={config['warmups']} repetitions={config['repetitions']}")
    if arguments.dry_run:
        return 0

    raw_path = campaign_dir / "raw.jsonl"
    completed_ids = existing_run_ids(raw_path)
    try:
        for case_index, case in enumerate(cases, start=1):
            binary = binaries[case["backend"]]
            dataset = datasets[case["dataset_id"]]
            print(
                f"[{case_index}/{len(cases)}] {case['dataset_id']} "
                f"{case['solver']} {case['backend']} t={case['threads']} "
                f"ranks={case.get('ranks', '-')} "
                f"block={case['block_size']} "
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
                    record = run_one(
                        repo_root,
                        config["campaign_id"],
                        campaign_dir,
                        binary,
                        dataset,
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
        print(f"benchmark runner: {error}", file=sys.stderr)
        raise SystemExit(1)
