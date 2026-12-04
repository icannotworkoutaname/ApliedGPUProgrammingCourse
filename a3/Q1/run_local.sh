#!/usr/bin/env bash
# Build, run and profile Q1 on a local Linux / WSL2 machine with an NVIDIA GPU.
# Usage: bash run_local.sh            (env overrides: CUDA_BIN, ARCH, NSYS, OUT, WORK)
set -uo pipefail

CUDA_BIN=${CUDA_BIN:-/usr/local/cuda-12.6/bin}
ARCH=${ARCH:-sm_86}                      # RTX 3060 Laptop = sm_86, Tesla T4 = sm_75
NVCC=$CUDA_BIN/nvcc
NCU=$CUDA_BIN/ncu
# nsys 2024.5 (bundled with CUDA 12.6) records no GPU kernels under WSL2 with this driver;
# use a newer Nsight Systems Linux CLI when available (see the A2 README).
NSYS=${NSYS:-$HOME/nsys2026/target-linux-x64/nsys}
[ -x "$NSYS" ] || NSYS=$CUDA_BIN/nsys
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HERE/results}
WORK=${WORK:-$HOME/hw3q1}                # build on the Linux filesystem (faster than /mnt)
SIZES="1024 10240 102400 1024000"        # the lengths asked for in the question
SWEEP_SIZES="$SIZES 10240000"            # one larger length for the optimization comparison

DISTS="uniform normal"
VERSIONS="0 1 2 3 4"
BLOCKS="64 128 256 512 1024"

mkdir -p "$WORK" "$OUT"
cp "$HERE/histogram.cu" "$WORK/"
cd "$WORK" || exit 1

echo "### environment"
{
  nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
  "$NVCC" --version | tail -2
  "$NSYS" --version
  "$NCU" --version | tail -1
} | tee "$OUT/environment.txt"

echo "### build"
"$NVCC" -O3 -lineinfo -arch="$ARCH" histogram.cu -o histogram || exit 1

echo "### Q1.6 histograms with the final kernel (version 3, block 256)"
for d in $DISTS; do
  for n in $SIZES; do
    ./histogram "$n" -d "$d" -o "$OUT/bins_${d}_$n.csv" | tee "$OUT/run_${d}_$n.txt"
    echo
  done
done

echo "### Q1.2/Q1.3 memory and atomic operations of one run, per kernel version"
{
  echo "dist N version grid input_reads global_atomics shared_atomics convert_reads convert_writes memset_writes"
  for d in $DISTS; do
    for n in $SIZES; do
      for v in $VERSIONS; do
        ./histogram "$n" -d "$d" -v "$v" -r 1 | awk -v d="$d" -v n="$n" -v v="$v" '
          /^Histogram kernel/ {g=$4}
          /^Validation/ && $2 != "PASS" {bad=1}
          /^Ops:/ {ops=$3" "$5" "$7" "$9" "$11" "$13}
          END {if (bad) print d, n, v, "VALIDATION-FAILED"; else print d, n, v, g, ops}'
      done
    done
  done
} | column -t | tee "$OUT/ops.txt"

echo "### Q1.2/Q1.3 cross-check with Nsight Compute (warp-level instruction counts, 1 launch)"
METRICS=smsp__sass_inst_executed_op_global_ld.sum,smsp__sass_inst_executed_op_global_red.sum,smsp__sass_inst_executed_op_global_atom.sum,smsp__sass_inst_executed_op_shared_atom.sum,smsp__sass_inst_executed_op_shared_st.sum
for d in $DISTS; do
  for n in 1024 1024000; do
    for v in $VERSIONS; do
      echo "== $d N=$n version $v"
      "$NCU" --kernel-name regex:'^histogram' --launch-skip 1 --launch-count 1 --metrics "$METRICS" \
        ./histogram "$n" -d "$d" -v "$v" -r 1 2>&1 | grep -E "^ +(smsp__|histogram)"
    done
  done
done | tee "$OUT/ncu_op_counts.txt"

echo "### Q1.1 kernel version sweep: GPU kernel durations from Nsight Systems (median of 51 launches, ns)"
nsys_median() {  # prints "<histogram median ns> <convert median ns>"
  "$NSYS" profile --trace=cuda --force-overwrite true -o "$WORK/sweep_tmp" "$@" > /dev/null 2>&1
  "$NSYS" stats --force-export=true --report cuda_gpu_kern_sum --format csv "$WORK/sweep_tmp.nsys-rep" 2>/dev/null \
    | awk -F, '{gsub(/"/, "")} /convert_kernel/ {c=$5; next} /^[0-9.]+,/ && /histogram/ {h=$5} END {print h, c}'
}
{
  echo "dist N version hist_med_ns convert_med_ns"
  for d in $DISTS; do
    for n in $SWEEP_SIZES; do
      for v in $VERSIONS; do
        echo "$d $n $v $(nsys_median ./histogram "$n" -d "$d" -v "$v" -r 50)"
      done
    done
  done
} | column -t | tee "$OUT/sweep_versions.txt"

echo "### Q1.1 block size sweep for version 3 (median of 51 launches, ns)"
{
  echo "dist N block grid hist_med_ns"
  for d in $DISTS; do
    for n in 1024000 10240000; do
      for b in $BLOCKS; do
        g=$(./histogram "$n" -d "$d" -b "$b" -r 1 | awk '/^Histogram kernel/ {print $4}')
        echo "$d $n $b $g $(nsys_median ./histogram "$n" -d "$d" -b "$b" -r 50 | cut -d' ' -f1)"
      done
    done
  done
} | column -t | tee "$OUT/sweep_blocks.txt"

echo "### Q1.7 Nsight Compute, N = 1024, final kernel (launch-skip 1 skips the warm-up launch)"
SECTIONS="--section SpeedOfLight --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis --section WarpStateStats"
for d in $DISTS; do
  "$NCU" --kernel-name histogram_kernel --launch-skip 1 --launch-count 1 $SECTIONS \
    ./histogram 1024 -d "$d" -r 1 2>&1 | tee "$OUT/ncu_1024_$d.txt"
  "$NCU" --kernel-name histogram_kernel --launch-skip 1 --launch-count 1 --set full -f \
    -o "$OUT/ncu_1024_${d}_full" ./histogram 1024 -d "$d" -r 1 > /dev/null
done
grep -E "^ +histogram|Shared Memory Configuration Size|Dynamic Shared Memory Per Block|Achieved Occupancy|Theoretical Occupancy|Waves Per SM|Grid Size|Block Size|Duration" \
  "$OUT"/ncu_1024_uniform.txt "$OUT"/ncu_1024_normal.txt | tee "$OUT/ncu_1024_summary.txt"

echo "### plots"
python3 "$HERE/plot_histograms.py" "$OUT"

echo "### done, results in $OUT"
