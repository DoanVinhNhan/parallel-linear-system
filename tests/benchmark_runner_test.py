#!/usr/bin/env python3
"""Small standard-library tests for benchmark expansion and aggregation."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def record(
    config_id: str,
    run_id: str,
    phase: str,
    status: str,
    solve_ms: float,
    backend: str = "sequential",
    threads: int = 1,
) -> dict[str, object]:
    return {
        "config_id": config_id,
        "run_id": run_id,
        "phase": phase,
        "runner_status": status,
        "case": {
            "dataset_id": "fixture",
            "solver": "cg",
            "backend": backend,
            "threads": threads,
            "block_size": 64,
        },
        "solver_result": {
            "status": "success" if status == "passed" else "not_spd",
            "solve_ms": solve_ms,
            "operation_ms": solve_ms,
            "io_ms": 1.0,
            "validation_ms": 2.0,
            "total_ms": solve_ms + 3.0,
        },
    }


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: benchmark_runner_test.py <repo-root>")
    repo_root = Path(sys.argv[1]).resolve()
    runner_dir = repo_root / "benchmarks" / "runner"
    sys.path.insert(0, str(runner_dir))

    from aggregate import aggregate_campaign
    from capture_environment import git_source_status
    from capture_mpi_environment import (
        parse_lscpu,
        redact_mpi_process_prefix,
        select_profile,
    )
    from run import (
        expand_cases,
        read_json,
        run_one,
        solver_command,
        validate_campaign_config,
    )
    from run_dot_product import (
        dot_command,
        expand_dot_cases,
        validate_dot_campaign_config,
    )

    config = {
        "solver_defaults": {"cg": {"check_every": 1}},
        "experiments": [
            {
                "dataset_ids": ["fixture"],
                "solvers": ["cg"],
                "backends": [
                    {"name": "sequential", "threads": [1]},
                    {"name": "openmp", "threads": [1, 2, 4]},
                ],
                "block_sizes": [64],
            }
        ],
    }
    cases = expand_cases(config)
    if len(cases) != 4 or len({item["config_id"] for item in cases}) != 4:
        raise AssertionError("case expansion should create four stable unique cases")

    gpu_campaign = {
        "schema_version": 1,
        "campaign_id": "gpu-test",
        "provider": "test",
        "environment_id": "fixture",
        "result_class": "scratch",
        "warmups": 0,
        "repetitions": 1,
        "dataset_manifest": "fixture.json",
        "binaries": {"cuda": "fixture"},
        "experiments": [
            {
                "dataset_ids": ["fixture"],
                "solvers": ["cg"],
                "backends": [
                    {
                        "name": "cuda",
                        "threads": [1],
                        "threads_per_block": [128, 256],
                    }
                ],
                "block_sizes": [64],
            }
        ],
    }
    validate_campaign_config(gpu_campaign)
    gpu_cases = expand_cases(gpu_campaign)
    if len(gpu_cases) != 2 or {
        item.get("threads_per_block") for item in gpu_cases
    } != {128, 256}:
        raise AssertionError(
            "CUDA expansion should preserve every threads-per-block choice"
        )

    mpi_campaign = {
        **gpu_campaign,
        "campaign_id": "mpi-test",
        "binaries": {"mpi": "fixture"},
        "mpi_launcher": {
            "executable": "mpiexec",
            "process_count_flag": "-n",
            "extra_args": ["--bind-to", "core"],
        },
        "experiments": [
            {
                "dataset_ids": ["fixture"],
                "solvers": ["cg"],
                "backends": [{"name": "mpi", "threads": [1], "ranks": [1, 2, 4]}],
                "block_sizes": [64],
            }
        ],
    }
    validate_campaign_config(mpi_campaign)
    mpi_cases = expand_cases(mpi_campaign)
    if [item["ranks"] for item in mpi_cases] != [1, 2, 4]:
        raise AssertionError("MPI expansion should preserve every rank count")
    mpi_command = solver_command(
        Path("/tmp/pls_solve"),
        {
            "n": 1,
            "matrix": Path("/tmp/A.bin"),
            "rhs": Path("/tmp/b.bin"),
            "x0": Path("/tmp/x0.bin"),
            "x_ref": Path("/tmp/x-ref.bin"),
        },
        mpi_cases[1],
        mpi_campaign["mpi_launcher"],
    )
    if mpi_command[:5] != ["mpiexec", "--bind-to", "core", "-n", "2"]:
        raise AssertionError("MPI command should prefix the solver with the launcher")

    topology = parse_lscpu(
        {
            "status": "available",
            "output": json.dumps(
                {
                    "lscpu": [
                        {"field": "Architecture:", "data": "x86_64"},
                        {"field": "CPU(s):", "data": "32"},
                        {"field": "Thread(s) per core:", "data": "2"},
                        {"field": "Core(s) per socket:", "data": "16"},
                        {"field": "Socket(s):", "data": "1"},
                        {"field": "NUMA node(s):", "data": "1"},
                    ]
                }
            ),
        }
    )
    if topology.get("physical_cores") != 16:
        raise AssertionError("MPI topology parser should derive physical cores")
    if select_profile(topology) != "physical-16-smt-32":
        raise AssertionError("MPI topology should select the 16-core SMT profile")
    physical_32 = {**topology, "physical_cores": 32, "threads_per_core": 1}
    if select_profile(physical_32) != "physical-32":
        raise AssertionError("MPI topology should select the 32-core profile")
    redacted_binding = redact_mpi_process_prefix(
        {
            "status": "available",
            "output": "[private-host:123] MCW rank 0 bound to core 0",
        }
    )
    if redacted_binding["output"] != (
        "[redacted-host] MCW rank 0 bound to core 0"
    ):
        raise AssertionError("MPI capture should redact host/PID prefixes")

    a100_campaigns = {
        "gpu-lightning-a100-validation.json": 3,
        "gpu-lightning-a100-tuning.json": 40,
        "gpu-lightning-a100-main.json": 27,
        "gpu-lightning-a100-tuned.json": 9,
    }
    for filename, expected_cases in a100_campaigns.items():
        campaign = read_json(repo_root / "configs" / "benchmark" / filename)
        validate_campaign_config(campaign)
        actual_cases = expand_cases(campaign)
        if len(actual_cases) != expected_cases:
            raise AssertionError(
                f"{filename} should expand to {expected_cases} cases, "
                f"got {len(actual_cases)}"
            )

    mpi_32_campaigns = {
        "mpi-lightning-32-validation.json": 15,
        "mpi-lightning-32-pilot-16core.json": 27,
        "mpi-lightning-32-pilot-32core.json": 33,
        "mpi-lightning-32-main-16core.json": 81,
        "mpi-lightning-32-main-32core.json": 99,
        "mpi-lightning-32-smt-16core.json": 24,
    }
    for filename, expected_cases in mpi_32_campaigns.items():
        campaign = read_json(repo_root / "configs" / "benchmark" / filename)
        validate_campaign_config(campaign)
        actual_cases = expand_cases(campaign)
        if len(actual_cases) != expected_cases:
            raise AssertionError(
                f"{filename} should expand to {expected_cases} cases, "
                f"got {len(actual_cases)}"
            )

    dot_campaigns = {
        "dot-product-lightning-16core-validation.json": 10,
        "dot-product-lightning-16core-main.json": 51,
        "dot-product-lightning-l4-validation.json": 4,
        "dot-product-lightning-l4-main.json": 15,
        "dot-product-lightning-a100-validation.json": 4,
        "dot-product-lightning-a100-main.json": 15,
    }
    for filename, expected_cases in dot_campaigns.items():
        campaign = read_json(repo_root / "configs" / "benchmark" / filename)
        validate_dot_campaign_config(campaign)
        actual_cases = expand_dot_cases(campaign)
        if len(actual_cases) != expected_cases:
            raise AssertionError(
                f"{filename} should expand to {expected_cases} cases, "
                f"got {len(actual_cases)}"
            )
        if len({case["config_id"] for case in actual_cases}) != expected_cases:
            raise AssertionError("dot-product config ids must be unique")

    dot_main = read_json(
        repo_root
        / "configs"
        / "benchmark"
        / "dot-product-lightning-16core-main.json"
    )
    dot_mpi_case = next(
        case
        for case in expand_dot_cases(dot_main)
        if case["backend"] == "mpi" and case["ranks"] == 2
    )
    generated_command = dot_command(
        Path("/tmp/pls_dot_product"),
        dot_mpi_case,
        dot_main["mpi_launcher"],
    )
    if generated_command[:5] != [
        "mpiexec",
        "--bind-to",
        "core",
        "--map-by",
        "core",
    ] or generated_command[5:7] != ["-n", "2"]:
        raise AssertionError("dot-product MPI command must preserve rank binding")

    dot_cuda_main = read_json(
        repo_root
        / "configs"
        / "benchmark"
        / "dot-product-lightning-l4-main.json"
    )
    dot_cuda_cases = expand_dot_cases(dot_cuda_main)
    cuda_case = next(
        case
        for case in dot_cuda_cases
        if case["backend"] == "cuda" and case["threads_per_block"] == 256
    )
    cuda_command = dot_command(Path("/tmp/pls_dot_product"), cuda_case)
    if cuda_command[-2:] != ["--threads-per-block", "256"]:
        raise AssertionError(
            "dot-product CUDA command must preserve threads per block"
        )

    invalid_cuda_campaign = {
        **dot_cuda_main,
        "experiments": [
            {
                "vector_lengths": [17],
                "backends": [
                    {
                        "name": "cuda",
                        "threads": [1],
                        "threads_per_block": [96],
                    }
                ],
            }
        ],
    }
    try:
        expand_dot_cases(invalid_cuda_campaign)
    except ValueError as error:
        if "power of two" not in str(error):
            raise
    else:
        raise AssertionError("invalid CUDA launch size must be rejected")

    with tempfile.TemporaryDirectory(prefix="pls-runner-test-") as temporary:
        campaign_dir = Path(temporary)
        records = [
            record("0123456789abcdef", "warmup", "warmup", "passed", 99.0),
            record("0123456789abcdef", "run-0", "measurement", "passed", 4.0),
            record("0123456789abcdef", "run-1", "measurement", "passed", 2.0),
            record("0123456789abcdef", "run-2", "measurement", "passed", 3.0),
            record(
                "3333333333333333",
                "omp-one",
                "measurement",
                "passed",
                2.5,
                "openmp",
                1,
            ),
            record(
                "1111111111111111",
                "omp-0",
                "measurement",
                "passed",
                1.0,
                "openmp",
                2,
            ),
            record(
                "1111111111111111",
                "omp-1",
                "measurement",
                "passed",
                1.5,
                "openmp",
                2,
            ),
            record(
                "1111111111111111",
                "omp-2",
                "measurement",
                "passed",
                2.0,
                "openmp",
                2,
            ),
            {
                **record(
                    "2222222222222222",
                    "mpi-0",
                    "measurement",
                    "passed",
                    1.5,
                    "mpi",
                    1,
                ),
                "case": {
                    "dataset_id": "fixture",
                    "solver": "cg",
                    "backend": "mpi",
                    "threads": 1,
                    "ranks": 2,
                    "block_size": 64,
                },
            },
            record("fedcba9876543210", "failed", "measurement", "failed", 1.0),
        ]
        with (campaign_dir / "raw.jsonl").open("w", encoding="utf-8") as stream:
            for item in records:
                stream.write(json.dumps(item) + "\n")

        report = aggregate_campaign(campaign_dir)
        if report["passed_measurements"] != 8:
            raise AssertionError("aggregator should count successful measurements")
        if report["runner_status_counts"] != {"failed": 1, "passed": 8}:
            raise AssertionError("aggregator should preserve failed measurements")
        if report["speedup_rows"] != 3:
            raise AssertionError("aggregator should pair parallel rows with their baseline")
        if report["scaling_rows"] != 2:
            raise AssertionError("aggregator should scale OpenMP from its one-thread row")

        summary = (campaign_dir / "summary" / "summary.csv").read_text(
            encoding="utf-8"
        )
        if "3.0" not in summary:
            raise AssertionError("median solve time should be written to summary")
        with (campaign_dir / "summary" / "speedup.csv").open(
            encoding="utf-8"
        ) as stream:
            speedups = list(csv.DictReader(stream))
        if len(speedups) != 3:
            raise AssertionError("speedup output should contain OpenMP and MPI rows")
        by_backend_units = {
            (row["backend"], row["parallel_units"]): row for row in speedups
        }
        if float(by_backend_units[("openmp", "2")]["solve_speedup"]) != 2.0:
            raise AssertionError("solve speedup should use matching medians")
        if float(by_backend_units[("openmp", "2")]["operation_speedup"]) != 2.0:
            raise AssertionError(
                "operation speedup should use matching end-to-end medians"
            )
        if (
            by_backend_units[("mpi", "2")]["ranks"] != "2"
            or float(
                by_backend_units[("mpi", "2")]["solve_efficiency"]
            )
            != 1.0
        ):
            raise AssertionError("MPI efficiency should divide speedup by rank count")
        with (campaign_dir / "summary" / "scaling.csv").open(
            encoding="utf-8"
        ) as stream:
            scaling = list(csv.DictReader(stream))
        scaling_by_units = {row["parallel_units"]: row for row in scaling}
        expected_scaling = 2.5 / 1.5
        if abs(
            float(scaling_by_units["2"]["solve_scaling_speedup"])
            - expected_scaling
        ) > 1.0e-12:
            raise AssertionError("OpenMP scaling must use its own one-thread row")

        fake_binary = campaign_dir / "fake-solver.py"
        fake_binary.write_text(
            "#!/usr/bin/env python3\nprint('not-json')\n", encoding="utf-8"
        )
        fake_binary.chmod(0o755)
        fake_case = {
            "config_id": "0011223344556677",
            "dataset_id": "fixture",
            "solver": "cg",
            "backend": "sequential",
            "threads": 1,
            "block_size": 64,
            "relative_tolerance": 1.0e-10,
            "max_iterations": 10,
            "check_every": 1,
            "accepted_statuses": ["success"],
        }
        fake_dataset = {
            "dataset_id": "fixture",
            "n": 1,
            "matrix": campaign_dir / "A.bin",
            "rhs": campaign_dir / "b.bin",
            "x0": campaign_dir / "x0.bin",
            "x_ref": campaign_dir / "x-ref.bin",
            "matrix_sha256": "0" * 64,
            "metadata": campaign_dir / "metadata.json",
        }
        failed = run_one(
            repo_root,
            "runner-test",
            campaign_dir,
            fake_binary,
            fake_dataset,
            fake_case,
            "measurement",
            0,
        )
        if failed["runner_status"] != "failed":
            raise AssertionError("invalid child output must be retained as a failed run")
        if failed["thread_environment"]["OMP_PLACES"] != "cores":
            raise AssertionError("benchmark runs should bind OpenMP places to cores")
        if not (campaign_dir / failed["stdout_log"]).is_file():
            raise AssertionError("failed child stdout log must be preserved")

        status_repo = campaign_dir / "status-repo"
        status_repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=status_repo, check=True)
        source_file = status_repo / "source.txt"
        source_file.write_text("base\n", encoding="utf-8")
        subprocess.run(["git", "add", "source.txt"], cwd=status_repo, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Runner Test",
                "-c",
                "user.email=runner@example.invalid",
                "commit",
                "-q",
                "-m",
                "base",
            ],
            cwd=status_repo,
            check=True,
        )
        result_file = status_repo / "results" / "verified" / "output.json"
        result_file.parent.mkdir(parents=True)
        result_file.write_text("{}\n", encoding="utf-8")
        source_file.write_text("changed\n", encoding="utf-8")
        status = git_source_status(status_repo)
        status_output = status.get("output", "")
        if status.get("status") != "available" or "source.txt" not in status_output:
            raise AssertionError("source changes must mark the worktree as dirty")
        if "results/verified/" in status_output:
            raise AssertionError("generated results must not mark source as dirty")

    status = git_source_status(repo_root)
    if status.get("status") != "available":
        raise AssertionError("source worktree status should be available")
    if "results/verified/" in status.get("output", ""):
        raise AssertionError("generated verified results must not mark source as dirty")

    print("Benchmark runner tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
