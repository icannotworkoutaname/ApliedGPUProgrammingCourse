"""Report figure 1. Usage: python3 figures/fig_baseline.py figures/baseline_breakdown.pdf"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ms per step, baseline kern_base.csv
ROWS = [
    ("cuBLAS SGEMM", "gemm", 908.92),
    ("matmul_forward_kernel4", "gemm", 415.02),
    ("softmax bwd", "t1", 16.72),
    ("GELU bwd + bias bwd", "t1", 16.27),
    ("AdamW", "other", 13.62),
    ("softmax fwd", "t1", 13.25),
    ("permute / unpermute", "other", 12.18),
    ("fused classifier", "t1", 11.44),
    ("layernorm bwd", "t1", 9.80),
    ("residual + layernorm fwd", "t1", 8.23),
    ("GELU fwd", "other", 5.83),
    ("encoder", "other", 0.40),
]
BLUE, GREY, LIGHT = "#2a74d4", "#b9b8ad", "#e4e3dc"

total = sum(r[2] for r in ROWS)
gemm = [r for r in ROWS if r[1] == "gemm"]
rest = sorted([r for r in ROWS if r[1] != "gemm"], key=lambda r: -r[2])
t1 = sum(r[2] for r in rest if r[1] == "t1")
oth = sum(r[2] for r in rest if r[1] == "other")
pct = lambda v: f"{v / total * 100:.1f}%"

plt.rcParams.update({"font.size": 9, "font.family": "serif"})
fig = plt.figure(figsize=(6.3, 4.6))
ax1 = fig.add_axes([0.02, 0.76, 0.96, 0.20])
ax2 = fig.add_axes([0.30, 0.03, 0.66, 0.62])

# share of the step
left = 0.0
for (name, _, ms), col in zip(gemm, [GREY, LIGHT]):
    ax1.barh(0, ms, left=left, color=col, edgecolor="white", height=0.9)
    ax1.text(left + 4, 0.6, f"{name}  {pct(ms)}", va="bottom", fontsize=8.5)
    left += ms
ax1.barh(0, t1, left=left, color=BLUE, edgecolor="white", height=0.9)
ax1.barh(0, oth, left=left + t1, color=LIGHT, edgecolor="white", height=0.9)
ax1.annotate(f"Task 1 scope {pct(t1)}", xy=(left + t1 / 2, -0.45), xytext=(left - 15, -1.05),
             ha="right", va="center", fontsize=8.5, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8, relpos=(1, 0.5), shrinkA=3))
ax1.annotate(f"other non-GEMM {pct(oth)}", xy=(left + t1 + oth / 2, -0.45), xytext=(left - 15, -1.75),
             ha="right", va="center", fontsize=8.5, color="#555555",
             arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8, relpos=(1, 0.5), shrinkA=3))
ax1.set_xlim(0, total)
ax1.set_ylim(-2.1, 1.9)
ax1.axis("off")
ax1.text(0, 1.9, f"GPU time per step: {total:.0f} ms (Colab T4, FP32, B = 4, T = 1024)", fontsize=9, va="bottom")

# non-GEMM kernels
names = [r[0] for r in rest]
vals = [r[2] for r in rest]
ys = range(len(rest))
ax2.barh(ys, vals, color=[BLUE if r[1] == "t1" else GREY for r in rest], height=0.62)
for y, v in zip(ys, vals):
    ax2.text(v + 0.2, y, f"{v:.1f} ms", va="center", fontsize=8)
ax2.set_yticks(list(ys))
ax2.set_yticklabels(names)
ax2.invert_yaxis()
ax2.set_xlim(0, max(vals) * 1.15)
ax2.set_xticks([])
for s in ("top", "right", "bottom"):
    ax2.spines[s].set_visible(False)
ax2.set_title(f"Non-GEMM remainder, {t1 + oth:.0f} ms per step, enlarged", fontsize=9, loc="left")
ax2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GREY)],
           labels=["Task 1 (K1–K6)", "unchanged"], loc="lower right", frameon=False, fontsize=8)

fig.savefig(sys.argv[1])
print("wrote", sys.argv[1])
