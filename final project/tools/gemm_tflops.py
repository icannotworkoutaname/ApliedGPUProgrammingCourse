"""GEMM TFLOPS of one GPT-2 124M training step, from an nsys kern_sum CSV.

Usage: python3 tools/gemm_tflops.py <kern.csv> <profiled steps> <B> <T> [SM clock MHz]
"""
import csv
import sys

L, C, NH, VP = 12, 768, 12, 50304
LANES, BOOST_MHZ = 2560, 1590


def main():
    path, steps, B, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    clock = float(sys.argv[5]) if len(sys.argv) > 5 else None
    BT = B * T
    lin_fwd = L * 2 * BT * C * (3 * C + C + 4 * C + 4 * C) + 2 * BT * C * VP
    att_fwd = L * 2 * (2 * BT * T * C)
    flops = {
        "matmul_forward_kernel4": lin_fwd,
        "cuBLAS": att_fwd + 2 * lin_fwd + 2 * att_fwd,
    }
    t = {"matmul_forward_kernel4": 0.0, "cuBLAS": 0.0}
    for r in csv.DictReader(open(path)):
        n = r["Name"].lower()
        if "matmul_forward_kernel4" in n:
            t["matmul_forward_kernel4"] += float(r["Total Time (ns)"]) / steps
        elif any(k in n for k in ("gemm", "cutlass", "splitkreduce")):
            t["cuBLAS"] += float(r["Total Time (ns)"]) / steps
    flops["all GEMMs"] = sum(flops.values())
    t["all GEMMs"] = sum(t.values())

    peak_boost = LANES * 2 * BOOST_MHZ * 1e6 / 1e12
    head = f"{'':24s} {'GFLOP/step':>10s} {'ms/step':>9s} {'TFLOPS':>7s} {'% peak@1590':>11s}"
    if clock:
        peak_clk = LANES * 2 * clock * 1e6 / 1e12
        head += f" {'% peak@' + str(int(clock)):>11s}"
    print(f"B={B} T={T}; FP32 peak {peak_boost:.2f} TFLOPS at {BOOST_MHZ} MHz"
          + (f", {peak_clk:.2f} TFLOPS at the measured {clock:.0f} MHz" if clock else ""))
    print(head)
    for k in ("matmul_forward_kernel4", "cuBLAS", "all GEMMs"):
        tf = flops[k] / (t[k] * 1e-9) / 1e12 if t[k] else float("nan")
        line = f"{k:24s} {flops[k] / 1e9:10.1f} {t[k] / 1e6:9.2f} {tf:7.2f} {tf / peak_boost * 100:10.1f}%"
        if clock:
            line += f" {tf / peak_clk * 100:10.1f}%"
        print(line)


if __name__ == "__main__":
    main()
