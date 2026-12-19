#!/usr/bin/env python3
"""Create reproducible SVG charts from a GPU benchmark speedup table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


SOLVERS = (
    ("jacobi", "Jacobi"),
    ("cg", "CG"),
    ("cholesky", "Blocked Cholesky"),
)
DATASETS = (
    ("ss-norris-fv1-principal-1024", "1,024"),
    ("ss-norris-fv1-principal-4096", "4,096"),
    ("ss-norris-fv1-original", "9,604"),
)
BACKENDS = (("openmp", "OpenMP", "#4472c4"), ("cuda", "CUDA", "#ed7d31"))


def save_svg(figure: plt.Figure, output: Path) -> None:
    figure.savefig(output, format="svg", bbox_inches="tight")
    lines = output.read_text(encoding="utf-8").splitlines()
    output.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8"
    )


def read_speedups(path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {
        (row["dataset_id"], row["solver"], row["backend"]): row
        for row in rows
    }


def add_bar_labels(axis: plt.Axes, bars: object) -> None:
    for bar in bars:
        value = bar.get_height()
        axis.annotate(
            f"{value:.2f}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90,
        )


def plot_speedup(
    rows: dict[tuple[str, str, str], dict[str, str]],
    metric: str,
    title: str,
    output: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
    x = np.arange(len(DATASETS))
    width = 0.36
    for axis, (solver, solver_label) in zip(axes, SOLVERS, strict=True):
        for backend_index, (backend, backend_label, color) in enumerate(BACKENDS):
            values = [
                float(rows[(dataset, solver, backend)][metric])
                for dataset, _ in DATASETS
            ]
            offset = (backend_index - 0.5) * width
            bars = axis.bar(
                x + offset,
                values,
                width,
                label=backend_label,
                color=color,
            )
            add_bar_labels(axis, bars)
        axis.axhline(1.0, color="#444444", linewidth=1, linestyle="--")
        axis.set_title(solver_label)
        axis.set_xticks(x, [label for _, label in DATASETS])
        axis.set_xlabel("Kích thước n")
        axis.set_yscale("log")
        axis.grid(axis="y", which="both", alpha=0.25)
    axes[0].set_ylabel("Speedup so với tuần tự (thang log)")
    axes[-1].legend(loc="upper left")
    figure.suptitle(title)
    figure.tight_layout()
    save_svg(figure, output)
    plt.close(figure)


def plot_openmp_efficiency(
    rows: dict[tuple[str, str, str], dict[str, str]], output: Path
) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(DATASETS))
    for solver, solver_label in SOLVERS:
        values = [
            float(rows[(dataset, solver, "openmp")]["solve_speedup"])
            / float(rows[(dataset, solver, "openmp")]["threads"])
            for dataset, _ in DATASETS
        ]
        axis.plot(x, values, marker="o", linewidth=2, label=solver_label)
        for index, value in enumerate(values):
            axis.annotate(
                f"{value:.3f}",
                (x[index], value),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    axis.set_xticks(x, [label for _, label in DATASETS])
    axis.set_xlabel("Kích thước n")
    axis.set_ylabel("Efficiency OpenMP = speedup solve / 8")
    axis.set_ylim(0, 1.0)
    axis.grid(alpha=0.25)
    axis.legend()
    axis.set_title("Hiệu suất sử dụng 8 luồng OpenMP trên Studio L4")
    figure.tight_layout()
    save_svg(figure, output)
    plt.close(figure)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("speedup_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_speedups(arguments.speedup_csv)
    plot_speedup(
        rows,
        "solve_speedup",
        "Speedup phần giải trên Lightning AI L4",
        arguments.output_dir / "gpu-solve-speedup.svg",
    )
    plot_speedup(
        rows,
        "total_speedup",
        "Speedup end-to-end trên Lightning AI L4",
        arguments.output_dir / "gpu-total-speedup.svg",
    )
    plot_openmp_efficiency(rows, arguments.output_dir / "gpu-openmp-efficiency.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
