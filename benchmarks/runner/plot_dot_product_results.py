#!/usr/bin/env python3
"""Create reproducible OpenMP/MPI dot-product scaling charts."""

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

matplotlib.rcParams["svg.hashsalt"] = "parallel-linear-system-dot-product"


BACKENDS = (("openmp", "OpenMP"), ("mpi", "MPI"))
DATASETS = (
    ("periodic-positive-int-v1-n1048576", r"$n=2^{20}$", "#4472c4"),
    ("periodic-positive-int-v1-n16777216", r"$n=2^{24}$", "#ed7d31"),
    ("periodic-positive-int-v1-n67108864", r"$n=2^{26}$", "#70ad47"),
)
PARALLEL_UNITS = [1, 2, 4, 6, 8, 10, 12, 16]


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
        rows = [
            row
            for row in csv.DictReader(stream)
            if row["solver"] == "dot_product"
        ]
    if not rows:
        raise ValueError(f"{path} has no dot-product rows")
    return rows


def series(
    rows: list[dict[str, str]], backend: str, dataset: str, metric: str
) -> tuple[list[int], list[float]]:
    selected = sorted(
        (
            (int(row["parallel_units"]), float(row[metric]))
            for row in rows
            if row["backend"] == backend and row["dataset_id"] == dataset
        ),
        key=lambda item: item[0],
    )
    if not selected:
        raise ValueError(f"missing {backend} rows for {dataset}")
    return [item[0] for item in selected], [item[1] for item in selected]


def plot_metric(
    rows: list[dict[str, str]],
    metric: str,
    title: str,
    ylabel: str,
    output: Path,
    ideal: str | None = None,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for axis, (backend, backend_label) in zip(axes, BACKENDS, strict=True):
        for dataset, dataset_label, color in DATASETS:
            units, values = series(rows, backend, dataset, metric)
            axis.plot(
                units,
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
                label="Lý tưởng" if backend == "mpi" else None,
            )
        elif ideal == "efficiency":
            axis.axhline(1.0, color="#666666", linewidth=1, linestyle="--")
            axis.set_ylim(0, 1.15)
        axis.set_title(backend_label)
        axis.set_xlabel("Số luồng" if backend == "openmp" else "Số MPI rank")
        axis.set_xticks(PARALLEL_UNITS)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel(ylabel)
    axes[-1].legend(loc="best", fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    save_svg(figure, output)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("speedup_csv", type=Path)
    parser.add_argument("scaling_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    arguments = parser.parse_args()

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    speedup_rows = read_rows(arguments.speedup_csv)
    scaling_rows = read_rows(arguments.scaling_csv)
    plot_metric(
        speedup_rows,
        "solve_speedup",
        "Tích vô hướng: speedup so với bản tuần tự",
        "Speedup",
        arguments.output_dir / "dot-product-application-speedup.svg",
    )
    plot_metric(
        scaling_rows,
        "solve_scaling_speedup",
        "Tích vô hướng: strong scaling từ một đơn vị xử lý",
        "Strong-scaling speedup",
        arguments.output_dir / "dot-product-scaling-speedup.svg",
        ideal="speedup",
    )
    plot_metric(
        scaling_rows,
        "solve_scaling_efficiency",
        "Tích vô hướng: hiệu suất strong scaling",
        "Efficiency",
        arguments.output_dir / "dot-product-scaling-efficiency.svg",
        ideal="efficiency",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
