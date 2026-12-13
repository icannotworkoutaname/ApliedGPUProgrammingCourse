#!/usr/bin/env bash
# Build, validate, benchmark and profile HW4 Q2 on a local Linux / WSL2 machine.
# Usage: bash run_local.sh [all|check|sweep|nsys|plots]   (default: all)
# Env overrides: CUDA_BIN, ARCH, NSYS, OUT, WORK, ROUNDS
set -uo pipefail

CUDA_BIN=${CUDA_BIN:-/usr/local/cuda-12.6/bin}
ARCH=${ARCH:-sm_86}                      # RTX 3060 Laptop = sm_86, Tesla T4 = sm_75
NVCC=$CUDA_BIN/nvcc
# nsys 2024.5 from CUDA 12.6 records no GPU activity under WSL2 with this
# driver; use the newer Linux CLI as in A2/A3.
NSYS=${NSYS:-$HOME/nsys2026/target-linux-x64/nsys}
[ -x "$NSYS" ] || NSYS=$CUDA_BIN/nsys
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HERE/results}
WORK=${WORK:-$HOME/hw4q2}                # build on the Linux filesystem
STEP=${1:-all}

SIZES="1024 2048 4096 8192 16384"
ROW_SEGS="4 8 16 32 64 128 256 512 1024 2048 4096"   # used while S <= M/4
TILES="64 128 256 512 1024 2048 4096 8192"           # used while T <= M/2

mkdir -p "$WORK" "$OUT"
cp "$HERE/matmul_streams.cu" "$WORK/"
cd "$WORK" || exit 1

ROUNDS=${ROUNDS:-3}
reps_for() { if [ "$1" -le 4096 ]; then echo 5; else echo 1; fi; }  # timed runs per program call
want() { [ "$STEP" = all ] || [ "$STEP" = "$1" ]; }

echo "### environment"
{
  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
  "$NVCC" --version | tail -2
  "$NSYS" --version
} > "$OUT/environment.txt" 2>&1

echo "### build"
"$NVCC" -O3 -lineinfo -arch="$ARCH" -Xcompiler -fopenmp matmul_streams.cu -o matmul_streams || exit 1
./matmul_streams 1024 -r 1 2>&1 >/dev/null | tee -a "$OUT/environment.txt"

if want check; then
  echo "### Q2.1 / Q2.4 correctness: every mode, dividing and non-dividing sizes, both orders"
  {
    ./matmul_streams 1024 -m base -r 1 -c 2>/dev/null | head -1
    for M in 1024 2048 4096 8192; do
      for args in "-m base" \
                  "-m rows -s 4" "-m rows -s 256" "-m rows -s 100" "-m rows -s 100 -o depth" \
                  "-m tiles -s 256" "-m tiles -s 200" "-m tiles -s 200 -o depth"; do
        ./matmul_streams "$M" $args -r 1 -c 2>/dev/null | tail -1
      done
    done
  } | tee "$OUT/correctness.csv"
  grep -c PASS "$OUT/correctness.csv" | xargs echo "PASS lines:"
fi

if want sweep; then
  # Q2.3 / Q2.4 timings. The configurations of one M are interleaved and the
  # whole set is repeated ROUNDS times; plot_q2.py takes the median over the
  # rounds. A laptop GPU changes its clock during a long sweep, and under
  # WSL2/WDDM a single kernel of many seconds (the 1-stream M = 16384 run) can
  # be stalled by context switches with the desktop; interleaving spreads
  # clock drift over all configurations and the median drops a stalled run.
  echo "### Q2.3 / Q2.4 interleaved sweep, $ROUNDS rounds (GPU clocks in gpu_clocks.csv)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,pstate,clocks_event_reasons.active \
    --format=csv -lms 1000 > "$OUT/gpu_clocks.csv" 2>/dev/null &
  SMI=$!
  {
    echo "round,$(./matmul_streams 1024 -m base -r 1 2>/dev/null | head -1)"
    for round in $(seq 1 "$ROUNDS"); do
      for M in $SIZES; do
        R=$(reps_for "$M")
        run() { ./matmul_streams "$M" "$@" -r "$R" 2>/dev/null | tail -1 | sed "s/^/$round,/"; }
        run -m base
        for S in $ROW_SEGS; do
          [ "$S" -le $((M / 4)) ] || continue
          run -m rows -s "$S" -o breadth
          run -m rows -s "$S" -o depth
        done
        for T in $TILES; do
          [ "$T" -le $((M / 2)) ] || continue
          run -m tiles -s "$T"
        done
      done
    done
  } | tee "$OUT/sweep.csv"
  kill "$SMI"
fi

if want nsys; then
  echo "### Q2.2 Nsight Systems profiles (one timed run each, marked by the NVTX range 'timed run')"
  prof() {  # name, args...
    local name=$1; shift
    "$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite true \
      -o "$OUT/nsys_$name" ./matmul_streams "$@" -r 1 > /dev/null 2>&1
    "$NSYS" export --type sqlite --force-overwrite true -o "$WORK/nsys_$name.sqlite" \
      "$OUT/nsys_$name.nsys-rep" > /dev/null 2>&1
    echo "$name: $*"
  }
  {
    prof base_2048          2048 -m base
    prof rows4_2048         2048 -m rows -s 4
    prof rows256_2048       2048 -m rows -s 256
    prof rows256_depth_2048 2048 -m rows -s 256 -o depth
    prof tiles256_2048      2048 -m tiles -s 256
    prof rows512_8192       8192 -m rows -s 512
    prof tiles1024_8192     8192 -m tiles -s 1024
  } | tee "$OUT/nsys_profiles.txt"
  python3 "$HERE/plot_q2.py" timeline "$WORK" "$OUT" | tee "$OUT/nsys_overlap.txt"
fi

if want plots || want all; then
  echo "### plots"
  python3 "$HERE/plot_q2.py" charts "$OUT" "$OUT"
fi

echo "### done, results in $OUT"
