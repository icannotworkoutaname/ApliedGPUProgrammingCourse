"""Plots for HW3 Q1. Usage: python3 plot_histograms.py <results dir>

Writes into the results directory:
  histogram_uniform.png, histogram_normal.png  the GPU histograms for the four input lengths (Q1.6)
  sweep_versions.png                           histogram kernel time per version and length (Q1.1)
"""
import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIZES = [1024, 10240, 102400, 1024000]
DISTS = ["uniform", "normal"]
DIST_COLOR = {"uniform": "#257de0", "normal": "#f47230"}  # fixed per distribution
VERSION_COLOR = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # categorical slots 1-5
VERSION_LABEL = [
    "v0 global atomics",
    "v1 shared, flush all bins",
    "v2 shared, skip empty bins",
    "v3 v2 + capped grid (final)",
    "v4 v3 + uint4 loads",
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 10,
    "text.color": TEXT,
    "axes.labelcolor": TEXT2,
    "axes.edgecolor": TEXT2,
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def launch_config(run_txt: Path) -> str:
    m = re.search(r"grid (\d+) x block (\d+)", run_txt.read_text())
    return f"grid {m.group(1)} × block {m.group(2)}" if m else ""


def plot_histograms(out: Path) -> None:
    for dist in DISTS:
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
        for ax, n in zip(axes.flat, SIZES):
            with open(out / f"bins_{dist}_{n}.csv") as f:
                rows = list(csv.DictReader(f))
            bins = [int(r["bin"]) for r in rows]
            counts = [int(r["count"]) for r in rows]
            ax.bar(bins, counts, width=1.0, linewidth=0, color=DIST_COLOR[dist])
            if max(counts) >= 100:  # show the saturation limit where it matters
                ax.axhline(127, color=TEXT2, linewidth=1, linestyle="--")
                ax.text(4095, 129, "saturation 127", ha="right", va="bottom", color=TEXT2, fontsize=8)
                ax.set_ylim(0, 140)
            ax.set_xlim(-1, 4096)
            ax.set_xticks([0, 1024, 2048, 3072, 4095])
            ax.set_title(f"N = {n:,}   ({launch_config(out / f'run_{dist}_{n}.txt')})", fontsize=10)
            ax.set_xlabel("bin")
            ax.set_ylabel("count")
        fig.suptitle(f"GPU histogram, {dist} input, 4096 bins saturated at 127", fontsize=12)
        fig.tight_layout()
        fig.savefig(out / f"histogram_{dist}.png")
        plt.close(fig)


def plot_version_sweep(out: Path) -> None:
    path = out / "sweep_versions.txt"
    if not path.exists():
        return
    data = {}  # (dist, n, version) -> microseconds
    for line in path.read_text().splitlines()[1:]:
        p = line.split()
        if len(p) >= 4 and p[3].replace(".", "").isdigit():
            data[(p[0], int(p[1]), int(p[2]))] = float(p[3]) / 1e3
    sizes = sorted({k[1] for k in data})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    width = 0.16
    for ax, dist in zip(axes, DISTS):
        for v in range(5):
            xs = [i + (v - 2) * width for i in range(len(sizes))]
            ys = [data.get((dist, n, v), 0) for n in sizes]
            ax.bar(xs, ys, width=width * 0.88, color=VERSION_COLOR[v], label=VERSION_LABEL[v])
        ax.set_yscale("log")
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([f"{n:,}" for n in sizes], rotation=20)
        ax.set_xlabel("input length N")
        ax.set_title(f"{dist} input", fontsize=11)
    axes[0].set_ylabel("histogram kernel time (µs, median, log scale)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Histogram kernel time per version (Nsight Systems, median of 51 launches)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "sweep_versions.png")
    plt.close(fig)


if __name__ == "__main__":
    results = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    plot_histograms(results)
    plot_version_sweep(results)
    print("plots written to", results)
