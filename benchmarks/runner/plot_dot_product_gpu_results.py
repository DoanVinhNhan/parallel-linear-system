#!/usr/bin/env python3
"""Create reproducible CUDA dot-product benchmark charts."""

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

matplotlib.rcParams["svg.hashsalt"] = "parallel-linear-system-dot-product-gpu"


SIZES = (1048576, 16777216, 67108864)
SIZE_LABELS = (r"$2^{20}$", r"$2^{24}$", r"$2^{26}$")
THREADS_PER_BLOCK = (64, 128, 256, 512)
COLORS = {
    64: "#4472c4",
    128: "#ed7d31",
    256: "#70ad47",
    512: "#a64d79",
}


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


def dataset_id(n: int) -> str:
    return f"periodic-positive-int-v1-n{n}"


def select(
    rows: list[dict[str, str]], n: int, backend: str, threads_per_block: int = 0
) -> dict[str, str]:
    matches = [
        row
        for row in rows
        if row["dataset_id"] == dataset_id(n)
        and row["backend"] == backend
        and (
            backend != "cuda"
            or int(row["threads_per_block"]) == threads_per_block
        )
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one {backend} row for n={n}, tpb={threads_per_block}"
        )
    return matches[0]


def plot_solve_time(rows: list[dict[str, str]], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 4.3))
    sequential = [
        float(select(rows, n, "sequential")["solve_ms_median"]) for n in SIZES
    ]
    axis.plot(
        SIZE_LABELS,
        sequential,
        marker="o",
        linewidth=2.2,
        color="#333333",
        label="Tuần tự",
    )
    for tpb in THREADS_PER_BLOCK:
        values = [
            float(select(rows, n, "cuda", tpb)["solve_ms_median"])
            for n in SIZES
        ]
        axis.plot(
            SIZE_LABELS,
            values,
            marker="o",
            linewidth=2,
            color=COLORS[tpb],
            label=f"CUDA {tpb} thread/block",
        )
    axis.set_yscale("log")
    axis.set_xlabel("Độ dài vector")
    axis.set_ylabel("Trung vị solve_ms (ms, thang log)")
    axis.set_title("Tích vô hướng trên L4: thời gian phần tính")
    axis.grid(alpha=0.25, which="both")
    axis.legend(fontsize=8)
    figure.tight_layout()
    save_svg(figure, output)
    plt.close(figure)


def plot_speedup(rows: list[dict[str, str]], output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 4.1))
    for tpb in THREADS_PER_BLOCK:
        solve_speedup: list[float] = []
        operation_speedup: list[float] = []
        for n in SIZES:
            sequential = select(rows, n, "sequential")
            cuda = select(rows, n, "cuda", tpb)
            solve_speedup.append(
                float(sequential["solve_ms_median"])
                / float(cuda["solve_ms_median"])
            )
            operation_speedup.append(
                float(sequential["operation_ms_median"])
                / float(cuda["operation_ms_median"])
            )
        axes[0].plot(
            SIZE_LABELS,
            solve_speedup,
            marker="o",
            linewidth=2,
            color=COLORS[tpb],
            label=f"{tpb} thread/block",
        )
        axes[1].plot(
            SIZE_LABELS,
            operation_speedup,
            marker="o",
            linewidth=2,
            color=COLORS[tpb],
            label=f"{tpb} thread/block",
        )
    for axis in axes:
        axis.axhline(1.0, color="#666666", linewidth=1, linestyle="--")
        axis.set_xlabel("Độ dài vector")
        axis.grid(alpha=0.25)
    axes[0].set_title("Speedup phần tính")
    axes[0].set_ylabel("Speedup so với tuần tự cùng máy")
    axes[1].set_title("Speedup toàn bộ lời gọi")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8, loc="upper left")
    figure.suptitle("Tích vô hướng trên L4: hai phạm vi speedup")
    figure.tight_layout()
    save_svg(figure, output)
    plt.close(figure)


def plot_bandwidth(rows: list[dict[str, str]], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 4.3))
    for tpb in THREADS_PER_BLOCK:
        bandwidth = []
        for n in SIZES:
            solve_ms = float(select(rows, n, "cuda", tpb)["solve_ms_median"])
            bandwidth.append((16.0 * n) / (solve_ms / 1000.0) / 1.0e9)
        axis.plot(
            SIZE_LABELS,
            bandwidth,
            marker="o",
            linewidth=2,
            color=COLORS[tpb],
            label=f"{tpb} thread/block",
        )
    axis.set_xlabel("Độ dài vector")
    axis.set_ylabel("Băng thông hiệu dụng (GB/s)")
    axis.set_title("Tích vô hướng trên L4: băng thông đọc hiệu dụng")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    save_svg(figure, output)
    plt.close(figure)


def plot_phases(rows: list[dict[str, str]], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 4.3))
    metrics = (
        ("allocation_ms_median", "Cấp phát + khởi tạo CUDA", "#4472c4"),
        ("h2d_ms_median", "Truyền H2D", "#ed7d31"),
        ("solve_ms_median", "Reduction + nhận scalar", "#70ad47"),
    )
    for metric, label, color in metrics:
        values = [float(select(rows, n, "cuda", 64)[metric]) for n in SIZES]
        axis.plot(
            SIZE_LABELS,
            values,
            marker="o",
            linewidth=2,
            color=color,
            label=label,
        )
    axis.set_yscale("log")
    axis.set_xlabel("Độ dài vector")
    axis.set_ylabel("Trung vị thời gian (ms, thang log)")
    axis.set_title("CUDA 64 thread/block: các thành phần thời gian")
    axis.grid(alpha=0.25, which="both")
    axis.legend(fontsize=8)
    figure.tight_layout()
    save_svg(figure, output)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    arguments = parser.parse_args()

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(arguments.summary_csv)
    plot_solve_time(rows, arguments.output_dir / "dot-product-cuda-solve-time.svg")
    plot_speedup(rows, arguments.output_dir / "dot-product-cuda-speedup.svg")
    plot_bandwidth(
        rows, arguments.output_dir / "dot-product-cuda-bandwidth.svg"
    )
    plot_phases(rows, arguments.output_dir / "dot-product-cuda-phases.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
