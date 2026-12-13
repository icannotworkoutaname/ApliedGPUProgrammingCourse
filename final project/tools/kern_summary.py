"""Kernel time per step by category, from an nsys cuda_gpu_kern_sum CSV.

Usage: python3 tools/kern_summary.py <kern_sum.csv> <num_profiled_steps> [top_n]
"""
import csv
import sys

CATEGORIES = [
    # first match wins
    ("GEMM (cuBLAS)", ["gemm", "sgemm", "cutlass", "ampere_", "turing_", "volta_", "sm80_", "sm75_", "splitKreduce"]),
    ("GEMM (matmul_forward_kernel4)", ["matmul_forward_kernel4"]),
    ("T1 residual + layernorm fwd", ["residual_forward", "layernorm_forward"]),
    ("T1 layernorm bwd", ["layernorm_backward"]),
    ("T1 gelu bwd + bias bwd", ["gelu_backward", "matmul_backward_bias", "bias_backward_kernel", "bias_finalize"]),
    ("T1 softmax fwd", ["softmax_forward"]),
    ("T1 softmax bwd", ["softmax_autoregressive_backward", "softmax_backward_kernel"]),
    ("T1 fused_classifier", ["fused_classifier"]),
    ("gelu fwd", ["gelu_forward"]),
    ("permute/unpermute", ["permute"]),
    ("encoder", ["encoder_"]),
    ("adamw", ["adamw"]),
]


def category(name):
    low = name.lower()
    for cat, keys in CATEGORIES:
        if any(k.lower() in low for k in keys):
            return cat
    return "other: " + name.split("(")[0][:40]


def main():
    path, steps = sys.argv[1], int(sys.argv[2])
    top_n = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    rows = list(csv.DictReader(open(path)))
    tot = sum(float(r["Total Time (ns)"]) for r in rows)
    print(f"GPU kernel time per step: {tot / steps / 1e6:.2f} ms\n")

    cats = {}
    for r in rows:
        c = category(r["Name"])
        cats[c] = cats.get(c, 0.0) + float(r["Total Time (ns)"])
    print("By category:")
    for c, t in sorted(cats.items(), key=lambda kv: -kv[1]):
        print(f"  {t / tot * 100:5.1f}%  {t / steps / 1e6:8.2f} ms/step  {c}")

    print(f"\nTop {top_n} kernels:")
    for r in rows[:top_n]:
        t = float(r["Total Time (ns)"])
        n = int(r["Instances"]) // steps
        print(f"  {t / tot * 100:5.1f}%  {t / steps / 1e6:8.2f} ms/step  x{n:<4d} {r['Name'][:80]}")


if __name__ == "__main__":
    main()
