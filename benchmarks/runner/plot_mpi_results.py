#!/usr/bin/env python3
"""Create reproducible SVG charts from an MPI benchmark speedup table."""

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

matplotlib.rcParams["svg.hashsalt"] = "parallel-linear-system-mpi"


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


def save_svg(figure: plt.Figure, output: Path) -> None:
    figure.savefig(
        output, format="svg", bbox_inches="tight", metadata={"Date": None}
    )
    lines = output.read_text(encoding="utf-8").splitlines()
    output.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8"
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    mpi_rows = [row for row in rows if row["backend"] == "mpi"]
    if not mpi_rows:
        raise ValueError("the speedup table has no MPI rows")
    return mpi_rows


def series(
    rows: list[dict[str, str]], dataset: str, solver: str, metric: str
) -> tuple[list[int], list[float]]:
    selected = sorted(
        (
            (int(row["ranks"]), float(row[metric]))
            for row in rows
            if row["dataset_id"] == dataset and row["solver"] == solver
        ),
        key=lambda item: item[0],
    )
    if not selected:
        raise ValueError(f"missing MPI rows for {dataset}/{solver}")
    return [item[0] for item in selected], [item[1] for item in selected]


def plot_speedup(
    rows: list[dict[str, str]], metric: str, title: str, output: Path
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for axis, (solver, solver_label) in zip(axes, SOLVERS, strict=True):
        maximum_rank = 1
        for dataset, dataset_label, color in DATASETS:
            ranks, values = series(rows, dataset, solver, metric)
            maximum_rank = max(maximum_rank, max(ranks))
            axis.plot(
                ranks,
                values,
                marker="o",
                linewidth=2,
                label=dataset_label,
                color=color,
            )
        axis.plot(
            [1, maximum_rank],
            [1, maximum_rank],
            color="#666666",
            linewidth=1,
            linestyle="--",
            label="Lý tưởng" if solver == "cholesky" else None,
        )
        axis.set_title(solver_label)
        axis.set_xlabel("Số MPI rank")
        axis.set_xticks([1, 2, 4, 6, 8, 10, 12, 16])
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Speedup so với bản tuần tự")
    axes[-1].legend(loc="upper left", fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    save_svg(figure, output)
    plt.close(figure)


def plot_efficiency(rows: list[dict[str, str]], output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for axis, (solver, solver_label) in zip(axes, SOLVERS, strict=True):
        for dataset, dataset_label, color in DATASETS:
            ranks, values = series(rows, dataset, solver, "solve_efficiency")
            axis.plot(
                ranks,
                values,
                marker="o",
                linewidth=2,
                label=dataset_label,
                color=color,
            )
        axis.axhline(1.0, color="#666666", linewidth=1, linestyle="--")
        axis.set_title(solver_label)
        axis.set_xlabel("Số MPI rank")
        axis.set_xticks([1, 2, 4, 6, 8, 10, 12, 16])
        axis.set_ylim(0, 1.15)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Efficiency = speedup solve / số rank")
    axes[-1].legend(loc="upper right", fontsize=8)
    figure.suptitle("Hiệu suất MPI trên 16 core vật lý")
    figure.tight_layout()
    save_svg(figure, output)
    plt.close(figure)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("speedup_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--file-prefix", default="mpi")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(arguments.speedup_csv)
    plot_speedup(
        rows,
        "solve_speedup",
        "Speedup phần giải MPI trên 16 core vật lý",
        arguments.output_dir / f"{arguments.file_prefix}-solve-speedup.svg",
    )
    plot_speedup(
        rows,
        "total_speedup",
        "Speedup end-to-end MPI trên 16 core vật lý",
        arguments.output_dir / f"{arguments.file_prefix}-total-speedup.svg",
    )
    plot_efficiency(
        rows,
        arguments.output_dir / f"{arguments.file_prefix}-solve-efficiency.svg",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
