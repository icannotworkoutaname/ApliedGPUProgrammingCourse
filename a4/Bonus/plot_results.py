"""Figures for HW4 Bonus from the CSVs produced by run_colab.sh.

Usage: python3 plot_results.py [results_dir]
Writes:
  results/bonus1_gflops.png          GFLOP/s and SpMV time vs dimX
  results/bonus3_relative_error.png  relative error vs nsteps (dimX=1024)
  results/bonus4_prefetch.png        prefetch on/off: first SpMV and loop time
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C_ON, C_OFF, C_ACCENT = "#257de0", "#f47230", "#00b894"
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
    "axes.grid.axis": "both",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def annotate_points(ax, xs, ys, fmt="{:.2f}", dy=5):
    for x, y in zip(xs, ys):
        ax.annotate(fmt.format(y), (x, y), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=7, color=TEXT2)


# ---------------------------------------------------------------- Bonus.1 --
def plot_bonus1(results_dir):
    rows = read_csv(results_dir / "bonus1_mean.csv")
    xs = [int(r["dimX"]) for r in rows]
    gflops = [float(r["gflops"]) for r in rows]
    mean_ms = [float(r["mean_spmv_ms"]) for r in rows]

    # Raw runs for error bars (std over the 3 runs)
    raw = read_csv(results_dir / "bonus1_gflops.csv")
    raw_by_x = {}
    for r in raw:
        raw_by_x.setdefault(int(r["dimX"]), []).append(float(r["gflops"]))
    std = []
    for x in xs:
        vals = raw_by_x[x]
        m = sum(vals) / len(vals)
        std.append((sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.errorbar(xs, gflops, yerr=std, color=C_ON, marker="o", ms=5,
                 lw=1.6, capsize=3, label="measured (mean of 3 runs)")
    theory_note = "2*nnz FLOP per SpMV, first call excluded"
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("dimX")
    ax1.set_ylabel("SpMV performance (GFLOP/s)")
    ax1.set_title("SpMV GFLOP/s vs dimX (nsteps=1000, T4)")
    ax1.text(0.02, 0.04, theory_note, transform=ax1.transAxes,
             fontsize=8, color=TEXT2)
    annotate_points(ax1, xs, gflops)

    ax2.plot(xs, mean_ms, color=C_ACCENT, marker="s", ms=5, lw=1.6)
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("dimX")
    ax2.set_ylabel("mean SpMV time (ms, first excluded)")
    ax2.set_title("SpMV duration vs dimX (nsteps=1000, T4)")
    annotate_points(ax2, xs, mean_ms, fmt="{:.4f}")

    fig.tight_layout()
    fig.savefig(results_dir / "bonus1_gflops.png")
    plt.close(fig)


# ---------------------------------------------------------------- Bonus.3 --
def plot_bonus3(results_dir):
    rows = read_csv(results_dir / "bonus3_relative_error.csv")
    xs = [int(r["nsteps"]) for r in rows]
    errs = [float(r["rel_error"]) for r in rows]
    tmpls = [float(r["rel_error_tmpl"]) for r in rows]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(xs, errs, color=C_ON, marker="o", ms=5, lw=1.6,
            label="official: ||temp - exact|| / ||exact||")
    ax.plot(xs, tmpls, color=C_OFF, marker="s", ms=5, lw=1.6,
            label="template: ||temp - exact|| / ||temp||")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("nsteps")
    ax.set_ylabel("relative error")
    ax.set_title("Relative error vs nsteps (dimX=1024, T4)")
    ax.legend(frameon=False, fontsize=8)
    annotate_points(ax, xs, errs, fmt="{:.3g}", dy=6)
    annotate_points(ax, xs, tmpls, fmt="{:.3g}", dy=-12)
    fig.tight_layout()
    fig.savefig(results_dir / "bonus3_relative_error.png")
    plt.close(fig)


# ---------------------------------------------------------------- Bonus.4 --
def plot_bonus4(results_dir):
    rows = read_csv(results_dir / "bonus4_prefetch_mean.csv")
    by_pf = {0: [], 1: []}
    for r in rows:
        by_pf[int(r["prefetch"])].append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for pf, color, label, marker in [
        (1, C_ON, "prefetch on", "o"),
        (0, C_OFF, "prefetch off", "s"),
    ]:
        rs = sorted(by_pf[pf], key=lambda r: int(r["dimX"]))
        xs = [int(r["dimX"]) for r in rs]
        first = [float(r["first_spmv_ms"]) for r in rs]
        loop = [float(r["loop_ms"]) for r in rs]
        ax1.plot(xs, first, color=color, marker=marker, ms=5, lw=1.6, label=label)
        ax2.plot(xs, loop, color=color, marker=marker, ms=5, lw=1.6, label=label)

    for ax, title, ylab in [
        (ax1, "First SpMV time (includes page faults)", "first SpMV (ms)"),
        (ax2, "Total time loop (nsteps=100)", "loop time (ms)"),
    ]:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("dimX")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.legend(frameon=False)
    fig.suptitle("Unified Memory prefetching on T4 (mean of 3 runs)", y=1.02)
    fig.tight_layout()
    fig.savefig(results_dir / "bonus4_prefetch.png")
    plt.close(fig)


def main():
    here = Path(__file__).resolve().parent
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "results"
    plot_bonus1(results_dir)
    plot_bonus3(results_dir)
    plot_bonus4(results_dir)
    print(f"wrote figures to {results_dir}")


if __name__ == "__main__":
    main()
