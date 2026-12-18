#!/usr/bin/env python3
"""Small standard-library tests for benchmark expansion and aggregation."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def record(
    config_id: str,
    run_id: str,
    phase: str,
    status: str,
    solve_ms: float,
) -> dict[str, object]:
    return {
        "config_id": config_id,
        "run_id": run_id,
        "phase": phase,
        "runner_status": status,
        "case": {
            "dataset_id": "fixture",
            "solver": "cg",
            "backend": "sequential",
            "threads": 1,
            "block_size": 64,
        },
        "solver_result": {
            "status": "success" if status == "passed" else "not_spd",
            "solve_ms": solve_ms,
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
    from run import expand_cases, run_one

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

    with tempfile.TemporaryDirectory(prefix="pls-runner-test-") as temporary:
        campaign_dir = Path(temporary)
        records = [
            record("0123456789abcdef", "warmup", "warmup", "passed", 99.0),
            record("0123456789abcdef", "run-0", "measurement", "passed", 4.0),
            record("0123456789abcdef", "run-1", "measurement", "passed", 2.0),
            record("0123456789abcdef", "run-2", "measurement", "passed", 3.0),
            record("fedcba9876543210", "failed", "measurement", "failed", 1.0),
        ]
        with (campaign_dir / "raw.jsonl").open("w", encoding="utf-8") as stream:
            for item in records:
                stream.write(json.dumps(item) + "\n")

        report = aggregate_campaign(campaign_dir)
        if report["passed_measurements"] != 3:
            raise AssertionError("aggregator should count successful measurements")
        if report["runner_status_counts"] != {"failed": 1, "passed": 3}:
            raise AssertionError("aggregator should preserve failed measurements")

        summary = (campaign_dir / "summary" / "summary.csv").read_text(
            encoding="utf-8"
        )
        if "3.0" not in summary:
            raise AssertionError("median solve time should be written to summary")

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
        if not (campaign_dir / failed["stdout_log"]).is_file():
            raise AssertionError("failed child stdout log must be preserved")

    print("Benchmark runner tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
