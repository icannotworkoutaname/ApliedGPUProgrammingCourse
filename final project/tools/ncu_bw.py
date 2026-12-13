"""Per-kernel time, DRAM bytes and throughput from an ncu --csv dump.

Usage: python3 tools/ncu_bw.py <ncu.csv>
"""
import csv
import sys
from collections import defaultdict

TO_NS = {"ns": 1, "us": 1e3, "ms": 1e6, "nsecond": 1, "usecond": 1e3, "msecond": 1e6, "second": 1e9}
TO_B = {"byte": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}


def num(s):
    return float(s.replace(",", ""))


def main():
    lines = [l for l in open(sys.argv[1]) if l.startswith(chr(34))]
    launches = defaultdict(dict)
    names = {}
    for r in csv.DictReader(lines):
        lid = r["ID"]
        names[lid] = r["Kernel Name"].split("(")[0].replace("void ", "")
        m, unit, v = r["Metric Name"], r["Metric Unit"], num(r["Metric Value"])
        if m == "gpu__time_duration.sum":
            v *= TO_NS[unit]
        elif m.startswith("dram__bytes"):
            v *= TO_B[unit]
        launches[lid][m] = v

    agg = defaultdict(lambda: defaultdict(float))
    for lid, m in launches.items():
        a = agg[names[lid]]
        t = m["gpu__time_duration.sum"]
        a["n"] += 1
        a["t"] += t
        a["bytes"] += m["dram__bytes_read.sum"] + m["dram__bytes_write.sum"]
        a["dram_pct_t"] += m["dram__throughput.avg.pct_of_peak_sustained_elapsed"] * t
        a["sm_pct_t"] += m["sm__throughput.avg.pct_of_peak_sustained_elapsed"] * t

    print(f"{'kernel':42s} {'n':>3s} {'time us':>9s} {'MB':>8s} {'GB/s':>7s} {'DRAM%':>6s} {'SM%':>5s}")
    for k, a in sorted(agg.items(), key=lambda kv: -kv[1]["t"]):
        t = a["t"]
        print(f"{k[:42]:42s} {int(a['n']):3d} {t / 1e3:9.1f} {a['bytes'] / 1e6:8.1f} "
              f"{a['bytes'] / t:7.1f} {a['dram_pct_t'] / t:6.1f} {a['sm_pct_t'] / t:5.1f}")


if __name__ == "__main__":
    main()
