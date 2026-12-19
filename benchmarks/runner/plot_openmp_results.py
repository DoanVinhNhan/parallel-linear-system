#!/usr/bin/env python3
"""Create reproducible SVG charts from OpenMP benchmark summary tables."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pls-matplotlib")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

matplotlib.rcParams["svg.hashsalt"] = "parallel-linear-system-openmp"


SOLVERS = (
    ("jacobi", "Jacobi"),
    ("cg", "CG"),
    ("cholesky", "Blocked Cholesky"),
)
DATASETS = (
    ("ss-norris-fv1-principal-1024", "n = 1.024", "#4472c4"),
    ("ss-norris-fv1-principal-4096", "n = 4.096", "#ed7d31"),
    ("ss-norris-fv1-original", "n = 9.604", "#70ad47"),
)
THREADS = [1, 2, 4, 6, 8, 10, 12, 16]


def save_svg(figure: plt.Figure, output: Path) -> None:
    figure.savefig(
        output, format="svg", bbox_inches="tight", metadata={"Date": None}
    )
    lines = output.read_text(encoding="utf-8").splitlines()
    output.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8"
    )


def read_backend_rows(path: Path, backend: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["backend"] == backend]
    if not rows:
        raise ValueError(f"{path} has no {backend} rows")
    return rows


def series(
    rows: list[dict[str, str]], dataset: str, solver: str, metric: str
) -> tuple[list[int], list[float]]:
    selected = sorted(
        (
            (int(row["parallel_units"]), float(row[metric]))
            for row in rows
            if row["dataset_id"] == dataset and row["solver"] == solver
        ),
        key=lambda item: item[0],
    )
    if not selected:
        raise ValueError(f"missing OpenMP rows for {dataset}/{solver}")
    return [item[0] for item in selected], [item[1] for item in selected]


def plot_three_panel(
    rows: list[dict[str, str]],
    metric: str,
    title: str,
    ylabel: str,
    output: Path,
    ideal: str | None = None,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for axis, (solver, solver_label) in zip(axes, SOLVERS, strict=True):
        for dataset, dataset_label, color in DATASETS:
            threads, values = series(rows, dataset, solver, metric)
            axis.plot(
                threads,
                values,
                marker="o",
                linewidth=2,
                label=dataset_label,
                color=color,
            )
        if ideal == "speedup":
            axis.plot(
                [1, 16],
                [1, 16],
                color="#666666",
                linewidth=1,
                linestyle="--",
                label="Lý tưởng" if solver == "cholesky" else None,
            )
        elif ideal == "efficiency":
            axis.axhline(1.0, color="#666666", linewidth=1, linestyle="--")
            axis.set_ylim(0, 1.15)
        axis.set_title(solver_label)
        axis.set_xlabel("Số luồng OpenMP")
        axis.set_xticks(THREADS)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel(ylabel)
    axes[-1].legend(loc="best", fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    save_svg(figure, output)
    plt.close(figure)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("speedup_csv", type=Path)
    parser.add_argument("scaling_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--file-prefix", default="openmp")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    speedup_rows = read_backend_rows(arguments.speedup_csv, "openmp")
    scaling_rows = read_backend_rows(arguments.scaling_csv, "openmp")
    plot_three_panel(
        speedup_rows,
        "solve_speedup",
        "Speedup OpenMP so với backend tuần tự",
        "Speedup phần giải",
        arguments.output_dir / f"{arguments.file_prefix}-application-speedup.svg",
    )
    plot_three_panel(
        scaling_rows,
        "solve_scaling_speedup",
        "Strong scaling OpenMP từ mốc OpenMP 1 luồng",
        "Scaling speedup phần giải",
        arguments.output_dir / f"{arguments.file_prefix}-scaling-speedup.svg",
        ideal="speedup",
    )
    plot_three_panel(
        scaling_rows,
        "solve_scaling_efficiency",
        "Hiệu suất strong scaling OpenMP trên 16 core vật lý",
        "Efficiency = scaling speedup / số luồng",
        arguments.output_dir / f"{arguments.file_prefix}-scaling-efficiency.svg",
        ideal="efficiency",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
