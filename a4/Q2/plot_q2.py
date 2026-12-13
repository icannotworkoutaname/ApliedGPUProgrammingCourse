"""Figures and Nsight Systems analysis for HW4 Q2.

  python3 plot_q2.py charts   <results dir> <out dir>
      sweep.csv -> q2_bars_rows.png    (Q2.3 bar chart)
                   q2_tuning_rows.png  (Q2.3 segment size)
                   q2_bars_tiles.png   (Q2.4 bar chart)
                   q2_tuning_tiles.png (Q2.4 tile size)
                   summary.csv         median over the rounds, per configuration
                   best.csv            the values behind the bar charts
  python3 plot_q2.py timeline <dir with nsys_*.sqlite> <out dir>
      one timeline_<name>.png per profile, drawn from the CUDA activity
      records inside the NVTX range 'timed run', and an overlap table on stdout.
"""
import csv
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIZES = [1024, 2048, 4096, 8192, 16384]
C_BASE, C_SMALL, C_BEST, C_EXTRA = "#8c8c8c", "#f47230", "#257de0", "#00b894"
C_H2D, C_KERN, C_D2H = "#257de0", "#00b894", "#f47230"
LINE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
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


# ------------------------------------------------------------------ charts --
def read_sweep(path):
    """Median over the rounds of each configuration (mode, M, size, order)."""
    runs = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (r["mode"], int(r["M"]), int(r["size"]), r["order"])
            runs[key].append(float(r["median_ms"]))
    rows = []
    for (mode, m, size, order), ts in sorted(runs.items()):
        ts.sort()
        rows.append({"mode": mode, "M": m, "size": size, "order": order,
                     "median_ms": ts[len(ts) // 2], "runs": ts})
    return rows


def grouped_bars(ax, groups, series):
    """series: list of (label, color, [ms per group], [annotation per group])."""
    n = len(series)
    width = 0.8 / n
    for k, (label, color, vals, notes) in enumerate(series):
        xs = [g + (k - (n - 1) / 2) * width for g in range(len(groups))]
        ax.bar(xs, vals, width * 0.92, color=color, label=label)
        for x, v, note in zip(xs, vals, notes):
            ax.text(x, v * 1.06, note, ha="center", va="bottom", fontsize=6.5,
                    color=TEXT2, rotation=90)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([str(g) for g in groups])
    ax.set_yscale("log")
    ax.set_xlabel("matrix dimension M")
    ax.set_ylabel("end-to-end time (ms, log scale)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")


def fmt_ms(v):
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def charts(src, dst):
    allrows = read_sweep(src / "sweep.csv")
    rows = [r for r in allrows if r["mode"] != "tiles"]
    tiles = [r for r in allrows if r["mode"] == "tiles"]
    with open(dst / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "M", "size", "order", "median_ms", "runs_ms"])
        for r in allrows:
            w.writerow([r["mode"], r["M"], r["size"], r["order"], r["median_ms"],
                        " ".join(f"{t:.3f}" for t in r["runs"])])
    base = {r["M"]: r["median_ms"] for r in rows if r["mode"] == "base"}
    seg = [r for r in rows if r["mode"] == "rows"]
    sizes = [m for m in SIZES if m in base]

    def pick(cands):
        return min(cands, key=lambda r: r["median_ms"])

    best_rows = {m: pick([r for r in seg if r["M"] == m]) for m in sizes}
    four = {m: pick([r for r in seg if r["M"] == m and r["size"] == 4
                     and r["order"] == "breadth"]) for m in sizes}
    best_tiles = {m: pick([r for r in tiles if r["M"] == m]) for m in sizes}
    small_t = min(r["size"] for r in tiles)
    small_tiles = {m: pick([r for r in tiles if r["M"] == m and r["size"] == small_t])
                   for m in sizes}

    def sp(m, r):
        return f"{fmt_ms(r['median_ms'])} ({base[m] / r['median_ms']:.2f}x)"

    # Q2.3 bar chart: exactly the three bars asked for.
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    grouped_bars(ax, sizes, [
        ("1 stream (original)", C_BASE, [base[m] for m in sizes],
         [fmt_ms(base[m]) for m in sizes]),
        ("4 streams, S_seg = 4 rows", C_SMALL, [four[m]["median_ms"] for m in sizes],
         [sp(m, four[m]) for m in sizes]),
        ("4 streams, best S_seg", C_BEST, [best_rows[m]["median_ms"] for m in sizes],
         [f"{sp(m, best_rows[m])} S={best_rows[m]['size']}" for m in sizes]),
    ])
    ax.set_title("C = A x B, A split into row segments over 4 streams")
    fig.savefig(dst / "q2_bars_rows.png")
    plt.close(fig)

    # Q2.4 bar chart: the same three bars for tiles, plus best row segments.
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    grouped_bars(ax, sizes, [
        ("1 stream (original)", C_BASE, [base[m] for m in sizes],
         [fmt_ms(base[m]) for m in sizes]),
        (f"4 streams, {small_t}x{small_t} tiles", C_SMALL,
         [small_tiles[m]["median_ms"] for m in sizes], [sp(m, small_tiles[m]) for m in sizes]),
        ("4 streams, best tile", C_BEST, [best_tiles[m]["median_ms"] for m in sizes],
         [f"{sp(m, best_tiles[m])} T={best_tiles[m]['size']}" for m in sizes]),
        ("4 streams, best row segment", C_EXTRA, [best_rows[m]["median_ms"] for m in sizes],
         [sp(m, best_rows[m]) for m in sizes]),
    ])
    ax.set_title("C = A x B, C split into T x T tiles over 4 streams")
    fig.savefig(dst / "q2_bars_tiles.png")
    plt.close(fig)

    # Tuning curves: speedup over 1 stream against segment / tile size.
    def tuning(path, data, xlabel, title, orders):
        fig, ax = plt.subplots(figsize=(7, 4))
        for c, m in zip(LINE_COLORS, sizes):
            for o, ls in orders:
                pts = sorted((r["size"], base[m] / r["median_ms"]) for r in data
                             if r["M"] == m and r["order"] == o)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=c,
                            marker="o", ms=3, label=f"M={m}" + (f" ({o})" if len(orders) > 1 else ""))
        ax.axhline(1.0, color=TEXT2, lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("speedup over 1 stream")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=7, ncol=2)
        fig.savefig(path)
        plt.close(fig)

    tuning(dst / "q2_tuning_rows.png", seg, "segment size S_seg (rows)",
           "Row segments: speedup vs segment size", [("breadth", "-"), ("depth", "--")])
    tuning(dst / "q2_tuning_tiles.png", tiles, "tile edge T (tile = T x T)",
           "Tiles: speedup vs tile size", [("breadth", "-")])

    with open(dst / "best.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["M", "base_ms", "rows4_ms", "best_rows_S", "best_rows_order",
                    "best_rows_ms", f"tiles{small_t}_ms", "best_tile_T", "best_tile_ms"])
        for m in sizes:
            w.writerow([m, base[m], four[m]["median_ms"], best_rows[m]["size"],
                        best_rows[m]["order"], best_rows[m]["median_ms"],
                        small_tiles[m]["median_ms"], best_tiles[m]["size"],
                        best_tiles[m]["median_ms"]])
    print((dst / "best.csv").read_text())


# ---------------------------------------------------------------- timeline --
def union(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(iv):
    return sum(e - s for s, e in iv)


def intersect(a, b):
    i = j = 0
    tot = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        tot += max(0, hi - lo)
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def timeline(src, dst):
    print("profile               total_ms  kernel_busy_ms  copy_busy_ms  copy_hidden_ms  "
          "hidden_%  first_kernel_ms  H2D_GB/s")
    for db in sorted(src.glob("nsys_*.sqlite")):
        name = db.stem[len("nsys_"):]
        con = sqlite3.connect(db)
        t0, t1 = con.execute(
            "SELECT start, end FROM NVTX_EVENTS WHERE text = 'timed run' "
            "ORDER BY start DESC LIMIT 1").fetchone()
        kern = con.execute(
            "SELECT start, end, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "WHERE start >= ? AND end <= ?", (t0, t1)).fetchall()
        mem = con.execute(
            "SELECT start, end, streamId, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY "
            "WHERE start >= ? AND end <= ?", (t0, t1)).fetchall()
        con.close()

        lanes = defaultdict(list)  # stream -> [(start, dur, color)]
        for s, e, sid in kern:
            lanes[sid].append((s, e - s, C_KERN))
        for s, e, sid, kind, _ in mem:
            lanes[sid].append((s, e - s, C_H2D if kind == 1 else C_D2H))

        ku = union([(s, e) for s, e, _ in kern])
        cu = union([(s, e) for s, e, *_ in mem])
        h2d = [(s, e, b) for s, e, _, k, b in mem if k == 1]
        bw = sum(b for *_, b in h2d) / max(1, length(union([(s, e) for s, e, _ in h2d])))
        first_k = (min(s for s, _, _ in kern) - min(s for s, *_ in mem)) / 1e6
        hidden = intersect(ku, cu)
        print(f"{name:20s} {(t1 - t0) / 1e6:9.2f} {length(ku) / 1e6:15.2f} "
              f"{length(cu) / 1e6:13.2f} {hidden / 1e6:15.2f} "
              f"{100 * hidden / max(1, length(cu)):8.1f} {first_k:16.2f} {bw:9.2f}")

        origin = min(s for lane in lanes.values() for s, _, _ in lane)
        sids = sorted(lanes)
        fig, ax = plt.subplots(figsize=(10, 0.55 * len(sids) + 1.2))
        for y, sid in enumerate(sids):
            for color in (C_H2D, C_KERN, C_D2H):
                bars = [((s - origin) / 1e6, d / 1e6) for s, d, c in lanes[sid] if c == color]
                ax.broken_barh(bars, (y - 0.35, 0.7), facecolors=color, edgecolors="white",
                               linewidth=0.3)
        ax.set_yticks(range(len(sids)))
        ax.set_yticklabels([f"stream {s}" for s in sids])
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("time since first copy (ms)")
        ax.set_title(f"{name}: one timed run (Nsight Systems CUDA trace)")
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_H2D, C_KERN, C_D2H)],
                  labels=["memcpy HtoD", "kernel", "memcpy DtoH"], frameon=False, fontsize=8,
                  loc="upper center", bbox_to_anchor=(0.5, -0.25 - 0.1 / len(sids)), ncol=3)
        fig.savefig(dst / f"timeline_{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("charts", "timeline"):
        sys.exit(__doc__)
    src, dst = Path(sys.argv[2]), Path(sys.argv[3])
    dst.mkdir(parents=True, exist_ok=True)
    (charts if sys.argv[1] == "charts" else timeline)(src, dst)
