#!/usr/bin/env python3
"""Capture a small, privacy-safe environment record for benchmark runs."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ALLOWED_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OMP_DYNAMIC",
    "OMP_PROC_BIND",
    "OMP_PLACES",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def run_command(arguments: Iterable[str], cwd: Path) -> dict[str, Any]:
    command = list(arguments)
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return {"status": "unavailable", "reason": str(error)}

    output = completed.stdout.strip() or completed.stderr.strip()
    return {
        "status": "available" if completed.returncode == 0 else "error",
        "exit_code": completed.returncode,
        "output": output,
    }


def first_line(result: dict[str, Any]) -> dict[str, Any]:
    copied = dict(result)
    if "output" in copied:
        copied["output"] = copied["output"].splitlines()[0]
    return copied


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_source_status(repo_root: Path) -> dict[str, Any]:
    """Return Git status for source files, excluding generated benchmark results."""
    return run_command(
        [
            "git",
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            ".",
            ":(exclude)results",
        ],
        repo_root,
    )


def capture_environment(
    repo_root: Path,
    provider: str,
    environment_id: str,
    binaries: dict[str, Path],
    preset_names: list[str],
) -> dict[str, Any]:
    git_commit_result = run_command(["git", "rev-parse", "HEAD"], repo_root)
    git_branch_result = run_command(
        ["git", "branch", "--show-current"], repo_root
    )
    git_status_result = git_source_status(repo_root)
    dirty = bool(git_status_result.get("output", "").strip())

    binary_records: dict[str, Any] = {}
    for name, path in binaries.items():
        binary_records[name] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }

    return {
        "schema_version": 1,
        "captured_at_utc": utc_now(),
        "provider": provider,
        "environment_id": environment_id,
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "cpu_topology": run_command(["lscpu", "--json"], repo_root),
            "numa_topology": run_command(["numactl", "--hardware"], repo_root),
        },
        "toolchain": {
            "cxx": first_line(run_command(["g++", "--version"], repo_root)),
            "cmake": first_line(run_command(["cmake", "--version"], repo_root)),
            "ninja": first_line(run_command(["ninja", "--version"], repo_root)),
            "mpicxx": first_line(run_command(["mpicxx", "--version"], repo_root)),
            "mpiexec": first_line(
                run_command(["mpiexec", "--version"], repo_root)
            ),
            "openmpi": first_line(
                run_command(["ompi_info", "--version"], repo_root)
            ),
            "nvcc": run_command(["nvcc", "--version"], repo_root),
            "compute_sanitizer": first_line(
                run_command(["compute-sanitizer", "--version"], repo_root)
            ),
        },
        "accelerator": {
            "nvidia_smi": run_command(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                repo_root,
            )
        },
        "thread_environment": {
            name: os.environ.get(name) for name in ALLOWED_THREAD_VARIABLES
        },
        "git": {
            "commit": git_commit_result.get("output"),
            "branch": git_branch_result.get("output"),
            "dirty": dirty,
            "status_entry_count": len(
                [line for line in git_status_result.get("output", "").splitlines() if line]
            ),
        },
        "build": {
            "presets": preset_names,
            "binaries": binary_records,
        },
        "privacy": {
            "environment_allowlist": list(ALLOWED_THREAD_VARIABLES),
            "excluded": [
                "account identifiers",
                "access tokens",
                "SSH key material",
                "unlisted environment variables",
            ],
        },
    }


def write_environment(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
