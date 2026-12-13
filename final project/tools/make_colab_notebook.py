"""Build the Colab T4 notebook with the Task 1 patch embedded.

Usage: python3 tools/make_colab_notebook.py <output.ipynb>
"""
import base64
import json
import os
import subprocess
import sys
import tempfile

BASE_COMMIT = "f1e2ace"  # upstream karpathy/llm.c
SOURCES = [
    ".gitignore", "Makefile", "train_gpt2_fp32.cu", "profile_gpt2_fp32.cu",
    "llmc/task1_kernels.cuh", "dev/task1/bench_task1.cu", "dev/task1/grad_check.cu",
    "tools/kern_summary.py", "tools/ncu_bw.py", "tools/gemm_tflops.py", "tools/make_colab_notebook.py",
]


def make_patch():
    # temporary index, the real one is left alone
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, GIT_INDEX_FILE=os.path.join(d, "index"))
        subprocess.run(["git", "read-tree", BASE_COMMIT], check=True, env=env)
        subprocess.run(["git", "add", "--"] + SOURCES, check=True, env=env)
        out = subprocess.run(["git", "diff", "--cached", "--binary", BASE_COMMIT],
                             check=True, env=env, capture_output=True)
    return out.stdout


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def build(patch_b64):
    cells = [
        md("""
# llm.c FP32 on a T4: baseline vs Task 1 kernels

Runtime: **GPU, T4** (Runtime → Change runtime type). Then Runtime → Run all.
Takes roughly 20–30 minutes. At the end `results_t4.zip` is downloaded.

What it produces (all in `/content/results`):

| file | content |
|---|---|
| `env.txt` | GPU, driver, nvcc |
| `test_gpt2fp32.txt`, `grad_check_*.txt` | correctness vs PyTorch (both builds) |
| `bench_task1_t4.txt` | per-kernel unit test + timing, baseline vs Task 1, FP32 and FP16 |
| `e2e_t4.txt` | full training step time, B=4 T=1024, warm-up then ABBA order; `e2e_clocks.csv` SM clock/temp/power log |
| `train_*.txt`, `train_*.log` | one epoch of tinyshakespeare per build: tok/s, train/val loss |
| `kern_*.txt` | nsys per-kernel/category time share per build |
| `gemm_tflops_*.txt` | GEMM FLOPs, time and TFLOPS vs FP32 peak (boost and measured clock) |
| `ncu_*.txt` | ncu DRAM throughput of the non-GEMM kernels per build |
| `*.png` | loss curves and time breakdown |

`*_base` binaries are the same source built with `-DUSE_TASK1=0` (original kernels).
"""),
        md("## 1. Environment"),
        code("""
%%bash
mkdir -p /content/results
{ nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version,clocks.max.sm --format=csv
  nvcc --version | tail -2; } | tee /content/results/env.txt
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q T4 || echo "WARNING: this is not a T4, numbers will not match the report"
"""),
        md("## 2. llm.c at the base commit + Task 1 patch"),
        code(f"""
import base64, subprocess
PATCH_B64 = "{patch_b64}"
open("/content/task1.patch", "wb").write(base64.b64decode(PATCH_B64))
subprocess.run("rm -rf /content/llm.c && git clone -q https://github.com/karpathy/llm.c.git /content/llm.c && "
               "cd /content/llm.c && git checkout -q {BASE_COMMIT} && git apply --whitespace=nowarn /content/task1.patch && git status --short",
               shell=True, check=True)
"""),
        code("""
%%bash
cd /content/llm.c
bash dev/download_starter_pack.sh > /dev/null 2>&1
ls -la gpt2_124M.bin gpt2_124M_debug_state.bin dev/data/tinyshakespeare/
"""),
        md("## 3. Build (sm_75)"),
        code("""
%%bash
cd /content/llm.c
make -j4 train_gpt2fp32cu train_gpt2fp32cu_base test_gpt2fp32cu profile_gpt2fp32cu profile_gpt2fp32cu_base \\
     bench_task1 grad_check grad_check_base GPU_COMPUTE_CAPABILITY=75 NO_MULTI_GPU=1 USE_CUDNN=0 > /content/results/build.log 2>&1 \\
  || { tail -30 /content/results/build.log; exit 1; }
grep -E "spill (stores|loads)" /content/results/build.log | sort | uniq -c
ls -la train_gpt2fp32cu train_gpt2fp32cu_base profile_gpt2fp32cu profile_gpt2fp32cu_base bench_task1 grad_check grad_check_base
"""),
        md("## 4. Correctness"),
        code("""
%%bash
cd /content/llm.c
./test_gpt2fp32cu > /content/results/test_gpt2fp32.txt 2>&1; tail -12 /content/results/test_gpt2fp32.txt
./grad_check_base | grep -v "^allocated\\|^\\[" > /content/results/grad_check_base.txt
./grad_check      | grep -v "^allocated\\|^\\[" > /content/results/grad_check_task1.txt
paste /content/results/grad_check_base.txt /content/results/grad_check_task1.txt | cut -c1-120
"""),
        md("## 5. Kernel unit tests + micro-benchmark (N = B·T = 4096, C = 768)"),
        code("""
%%bash
cd /content/llm.c
./bench_task1 4096 | tee /content/results/bench_task1_t4.txt
"""),
        md("""
## 6. Full training step, B=4 T=1024 (warm-up, then ABBA order, clock logged)
"""),
        code("""
%%bash
cd /content/llm.c
R=/content/results
./profile_gpt2fp32cu_base -b 4 -t 1024 -n 60 > /dev/null   # warm-up, discarded
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw \\
  --format=csv,noheader,nounits -lms 200 > $R/e2e_clocks.csv &
SMI=$!
for v in base task1 task1 base base task1 task1 base; do
  b=./profile_gpt2fp32cu; [ $v = base ] && b=./profile_gpt2fp32cu_base
  t0=$(date +%s.%N)
  out=$($b -b 4 -t 1024 -n 20)
  t1=$(date +%s.%N)
  echo "$v $t0 $t1 $(echo "$out" | grep "mean step") | $(echo "$out" | grep "device memory")"
done | tee $R/e2e_t4.txt
kill $SMI
"""),
        code("""
import re, statistics
from datetime import datetime
R = "/content/results"
smi = []
for l in open(f"{R}/e2e_clocks.csv"):
    f = [x.strip() for x in l.split(",")]
    try:
        smi.append((datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp(), *map(float, f[1:5])))
    except (ValueError, IndexError):
        pass
runs = []
for l in open(f"{R}/e2e_t4.txt"):
    if "mean step" not in l:
        continue
    v, t0, t1 = l.split()[:3]
    ms = float(re.search(r"mean step time ([\\d.]+)", l).group(1))
    w = [s for s in smi if float(t0) <= s[0] <= float(t1)]
    avg = lambda i: statistics.mean(s[i] for s in w) if w else float("nan")
    runs.append((v, ms, avg(1), avg(3), avg(4)))
print("run  build   ms/step   SM MHz   temp C   power W")
for i, (v, ms, clk, tmp, pw) in enumerate(runs):
    print(f"{i:3d}  {v:6s} {ms:8.1f} {clk:8.0f} {tmp:8.1f} {pw:9.1f}")
pairs = [runs[i:i + 2] for i in range(0, len(runs) - 1, 2)]
ratios = [(a[1] / b[1]) if a[0] == "base" else (b[1] / a[1]) for a, b in pairs]
for v in ("base", "task1"):
    xs = [r[1] for r in runs if r[0] == v]
    print(f"{v:6s} mean {statistics.mean(xs):8.1f} ms/step ({4*1024/statistics.mean(xs)*1e3:5.0f} tok/s)")
print("speedup per adjacent pair (base/task1):", " ".join(f"{x:.4f}" for x in ratios))
print(f"speedup, mean of pairs: {statistics.mean(ratios):.4f}x")
clks = [r[2] for r in runs]
print(f"SM clock range over the runs: {min(clks):.0f}-{max(clks):.0f} MHz")
"""),
        md("""
## 7. One epoch of tinyshakespeare per build (loss curves)
"""),
        code("""
%%bash
cd /content/llm.c
for v in base task1; do
  b=./train_gpt2fp32cu; [ $v = base ] && b=./train_gpt2fp32cu_base
  $b -b 4 -t 1024 -v 10 -m 20 -s 100000 -o /content/results/train_$v.log > /content/results/train_$v.txt 2>&1
  echo "$v: $(grep "total average iteration time" /content/results/train_$v.txt) | last val: $(grep "^val loss" /content/results/train_$v.txt | tail -1)"
done
"""),
        md("## 8. Nsight Systems: time share per kernel / category, GEMM TFLOPS"),
        code("""
%%bash
NSYS=$(which nsys 2>/dev/null || ls /usr/local/cuda*/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1)
if [ -z "$NSYS" ]; then
  apt-get update -qq > /dev/null && apt-get install -y -qq nsight-systems-cli > /dev/null 2>&1
  NSYS=$(which nsys 2>/dev/null || ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1)
fi
echo "nsys: $NSYS"; $NSYS --version
cd /content/llm.c
for v in base task1; do
  b=./profile_gpt2fp32cu; [ $v = base ] && b=./profile_gpt2fp32cu_base
  nvidia-smi --query-gpu=clocks.sm,utilization.gpu --format=csv,noheader,nounits -lms 200 > /content/results/nsys_clocks_$v.csv &
  SMI=$!
  $NSYS profile --capture-range=cudaProfilerApi --capture-range-end=stop -t cuda -f true \\
        -o /content/results/nsys_$v $b -b 4 -t 1024 -n 3 > /dev/null 2>&1
  kill $SMI
  # median SM clock while busy
  CLK=$(awk -F', ' '$2 >= 90 {print $1}' /content/results/nsys_clocks_$v.csv | sort -n | awk '{a[NR] = $1} END {if (NR) print a[int((NR + 1) / 2)]}')
  $NSYS stats -q --report cuda_gpu_kern_sum --format csv /content/results/nsys_$v.nsys-rep > /content/results/kern_$v.csv
  python3 tools/kern_summary.py /content/results/kern_$v.csv 3 30 > /content/results/kern_$v.txt
  python3 tools/gemm_tflops.py /content/results/kern_$v.csv 3 4 1024 $CLK > /content/results/gemm_tflops_$v.txt
  echo "== $v (median SM clock while busy: $CLK MHz)"; sed -n 1,20p /content/results/kern_$v.txt; cat /content/results/gemm_tflops_$v.txt
done
"""),
        md("## 9. Nsight Compute: DRAM throughput of the non-GEMM kernels (1 layer, 1 step)"),
        code("""
%%bash
cd /content/llm.c
NCU=$(which ncu 2>/dev/null || ls /usr/local/cuda*/bin/ncu | head -1)
for v in base task1; do
  b=./profile_gpt2fp32cu; [ $v = base ] && b=./profile_gpt2fp32cu_base
  $NCU --profile-from-start off -k "regex:^(?!.*(gemm|Kernel2|matmul_forward|splitK)).*" \\
       --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed \\
       --csv $b -b 4 -t 1024 -l 1 -n 1 > /content/results/ncu_$v.csv 2> /content/results/ncu_$v.err
  if grep -q ERR_NVGPUCTRPERM /content/results/ncu_$v.csv /content/results/ncu_$v.err; then
    echo "ncu: performance counters not allowed in this runtime (ERR_NVGPUCTRPERM), skipping"; break
  fi
  python3 tools/ncu_bw.py /content/results/ncu_$v.csv | tee /content/results/ncu_$v.txt
done
"""),
        md("## 10. Figures"),
        code("""
import re
import matplotlib.pyplot as plt

def read_log(path):
    tr, va = [], []
    for line in open(path):
        m = re.match(r"s:(\\d+) (trl|tel):([\\d.]+)", line)
        if m:
            (tr if m.group(2) == "trl" else va).append((int(m.group(1)), float(m.group(3))))
    return tr, va

fig, ax = plt.subplots(figsize=(7, 4))
style = {"base": dict(color="tab:gray", lw=4, alpha=0.5), "task1": dict(color="tab:blue", lw=1.2, ls="--")}
for v in ("base", "task1"):
    tr, va = read_log(f"/content/results/train_{v}.log")
    ax.plot(*zip(*tr), **{**style[v], "alpha": 0.3, "lw": style[v]["lw"] / 2}, label=f"{v} train")
    ax.plot(*zip(*va), marker="o", ms=4, **style[v], label=f"{v} val (final {va[-1][1]:.4f})")
ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.set_title("GPT-2 124M FP32 on tinyshakespeare, T4, B=4 T=1024")
ax.legend(); fig.tight_layout(); fig.savefig("/content/results/loss_curves.png", dpi=150)

def categories(path):
    out = {}
    for line in open(path):
        m = re.match(r"\\s+([\\d.]+)%\\s+([\\d.]+) ms/step\\s+(.+)$", line)
        if line.startswith("Top"):
            break
        if m:
            out[m.group(3).strip()] = float(m.group(2))
    return out

b, t = categories("/content/results/kern_base.txt"), categories("/content/results/kern_task1.txt")
names = sorted(set(b) | set(t), key=lambda k: -b.get(k, t.get(k, 0)))
fig, ax = plt.subplots(figsize=(8, 5))
y = range(len(names))
ax.barh([i + 0.2 for i in y], [b.get(n, 0) for n in names], height=0.4, color="tab:gray", label="base")
ax.barh([i - 0.2 for i in y], [t.get(n, 0) for n in names], height=0.4, color="tab:blue", label="task1")
ax.set_yticks(list(y)); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xscale("log")
ax.set_xlabel("ms per training step (log scale)"); ax.set_title("GPU time per kernel category, T4, B=4 T=1024")
ax.legend(); fig.tight_layout(); fig.savefig("/content/results/time_breakdown.png", dpi=150)
plt.show()
"""),
        md("## 11. Download everything"),
        code("""
%%bash
cd /content && rm -f results_t4.zip && zip -qr results_t4.zip results -x "results/*.nsys-rep" "results/*.sqlite" && ls -la results_t4.zip
"""),
        code("""
from google.colab import files
files.download("/content/results_t4.zip")
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


def main():
    patch = make_patch()
    nb = build(base64.b64encode(patch).decode())
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"wrote {sys.argv[1]} (patch {len(patch) / 1024:.1f} KiB, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
