#!/usr/bin/env bash
# Build, benchmark and profile HW4 Bonus (1D heat equation) on a Colab T4.
# Usage (from the directory containing heat.cu, e.g. /content/Bonus):
#   bash run_colab.sh
set -euo pipefail

mkdir -p results
: > results/run_log.txt

echo '=== environment ==='
cat > /tmp/env_versions.cu <<'EOF'
#include <stdio.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
int main() {
  int dev = 0, rt = 0, drv = 0, cb = 0, cs = 0;
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, dev);
  cudaRuntimeGetVersion(&rt);
  cudaDriverGetVersion(&drv);
  cublasHandle_t bh; cublasCreate(&bh);
  cublasGetVersion(bh, &cb);
  cublasDestroy(bh);
  cusparseHandle_t sh; cusparseCreate(&sh);
  cusparseGetVersion(sh, &cs);
  cusparseDestroy(sh);
  printf("GPU: %s (compute capability %d.%d, %d SMs, %.1f GiB)\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  printf("CUDA driver version: %d.%d\n", drv / 1000, (drv % 1000) / 10);
  printf("CUDA runtime version: %d.%d\n", rt / 1000, (rt % 1000) / 10);
  printf("cuBLAS version: %d\n", cb);
  printf("cuSPARSE version: %d\n", cs);
  return 0;
}
EOF
nvcc -O3 -arch=sm_75 /tmp/env_versions.cu -o /tmp/env_versions -lcublas -lcusparse
{
  echo "date: $(date -u)"
  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
  /tmp/env_versions
  echo '--- nvcc ---'
  nvcc --version | tail -2
  echo '--- ncu ---'
  ncu --version 2>&1 | tail -2
  echo '--- nsys ---'
  nsys --version 2>&1 | tail -1
  echo '--- profiling note ---'
  echo 'ncu is run with --clock-control none because GPU clocks cannot be locked on Colab T4.'
} > results/environment.txt 2>&1
cat results/environment.txt

echo '=== build (sm_75 / T4) ==='
nvcc -O3 -lineinfo -arch=sm_75 heat.cu -o heat -lcublas -lcusparse
echo 'build OK'

CSV_HEADER='run,dimX,nsteps,iters,prefetch,spmv_ms_total,first_spmv_ms,loop_ms,gflops,rel_error,rel_error_tmpl'

# Run ./heat, append the full output to results/run_log.txt, append a CSV row
# with the RESULT line prefixed by the run label, and echo the RESULT line.
run_heat() {
  local csv=$1 label=$2; shift 2
  local out line
  out=$(./heat "$@" 2>&1) || { printf '%s\n' "$out"; return 1; }
  printf '%s\n' "$out" >> results/run_log.txt
  line=$(printf '%s\n' "$out" | grep '^RESULT,' | head -1 || true)
  if [ -z "$line" ]; then
    printf 'ERROR: no RESULT line for ./heat %s\n' "$*" >&2
    printf '%s\n' "$out" >&2
    return 1
  fi
  printf '%s,%s\n' "$label" "${line#RESULT,}" >> "$csv"
  printf '%s\n' "$line"
}

echo '=== Bonus.1: SpMV performance vs dimX (nsteps=1000, 3 runs) ==='
B1=results/bonus1_gflops.csv
echo "$CSV_HEADER" > "$B1"
for X in 1024 2048 4096 8192 65536 1048576; do
  for r in 1 2 3; do
    echo "-- dimX=$X run=$r"
    run_heat "$B1" "$r" "$X" 1000 1
  done
done

echo '=== Bonus.3: relative error vs nsteps (dimX=1024) ==='
B3=results/bonus3_relative_error.csv
echo "$CSV_HEADER" > "$B3"
for N in 100 1000 5000 10000 20000; do
  echo "-- nsteps=$N"
  run_heat "$B3" 1 1024 "$N" 1
done

echo '=== Bonus.4: prefetch 0 vs 1 (nsteps=100, 3 runs) ==='
B4=results/bonus4_prefetch.csv
echo "$CSV_HEADER" > "$B4"
for r in 1 2 3; do
  for X in 1024 65536 1048576 16777216; do
    for PF in 1 0; do
      echo "-- dimX=$X prefetch=$PF run=$r"
      run_heat "$B4" "$r" "$X" 100 "$PF"
    done
  done
done

echo '=== aggregate mean CSVs ==='
python3 - <<'EOF'
import csv
from collections import defaultdict

def mean_csv(src, dst, keys):
    with open(src) as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out_fields = keys + ['runs', 'iters', 'spmv_ms_total', 'first_spmv_ms',
                         'loop_ms', 'mean_spmv_ms', 'gflops', 'rel_error',
                         'rel_error_tmpl']
    with open(dst, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(out_fields)
        for k in sorted(groups, key=lambda t: [float(x) for x in t]):
            rs = groups[k]
            n = len(rs)
            def col(name):
                return [float(r[name]) for r in rs]
            def mean(xs):
                return sum(xs) / len(xs)
            iters = mean(col('iters'))
            total = mean(col('spmv_ms_total'))
            first = mean(col('first_spmv_ms'))
            loop = mean(col('loop_ms'))
            steady = [((float(r['spmv_ms_total']) - float(r['first_spmv_ms'])) /
                       (float(r['iters']) - 1)) if float(r['iters']) > 1
                      else float(r['first_spmv_ms']) for r in rs]
            row = list(k) + [n, f'{iters:.3f}', f'{total:.6f}', f'{first:.6f}',
                             f'{loop:.6f}', f'{mean(steady):.6f}',
                             f'{mean(col("gflops")):.6f}', f'{mean(col("rel_error")):.6e}',
                             f'{mean(col("rel_error_tmpl")):.6e}']
            w.writerow(row)

mean_csv('results/bonus1_gflops.csv', 'results/bonus1_mean.csv', ['dimX'])
mean_csv('results/bonus4_prefetch.csv', 'results/bonus4_prefetch_mean.csv',
         ['dimX', 'prefetch'])
EOF
cat results/bonus1_mean.csv
echo
cat results/bonus4_prefetch_mean.csv

echo '=== Bonus.2: Nsight Compute profile of the SpMV kernel (dimX=1048576) ==='
# The second SpMV is profiled (launch-skip 1) so the first-call lazy setup is
# excluded. The main SpMV kernel is cuSPARSE's csrmv_v3_kernel (csrmv_v3 is the
# generic CUSPARSE_SPMV_ALG_DEFAULT implementation for CSR).
ncu --clock-control none --set full --kernel-name regex:csrmv_v3_kernel \
    --launch-skip 1 --launch-count 1 -f \
    -o results/ncu_spmv_1048576 \
    ./heat 1048576 4 > results/ncu_run_log.txt 2>&1
ncu --import results/ncu_spmv_1048576.ncu-rep --page details > results/ncu_details.txt 2>&1
ncu --import results/ncu_spmv_1048576.ncu-rep --page raw --csv > results/ncu_raw.csv 2>&1

python3 - <<'EOF'
import csv
import re

DIMX = 1048576
NNZ = 3 * DIMX - 6

with open('results/ncu_raw.csv') as f:
    rows = list(csv.reader(f))
hdr = [h.strip('"') for h in rows[0]]
units = rows[1]
vals = rows[2]
d = {h: (vals[i], units[i]) for i, h in enumerate(hdr)}

def get(name, default=''):
    v, u = d.get(name, (default, ''))
    return v, u

selected = [
    ('gpu__time_duration.sum', 'duration'),
    ('gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed', 'dram_throughput_pct'),
    ('dram__bytes.sum.per_second', 'dram_bytes_per_second'),
    ('sm__throughput.avg.pct_of_peak_sustained_elapsed', 'sm_throughput_pct'),
    ('sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed', 'fp64_pipe_active_pct'),
    ('sm__warps_active.avg.pct_of_peak_sustained_active', 'achieved_occupancy_pct'),
    ('sm__inst_executed.avg.per_cycle_active', 'ipc_active'),
    ('sm__inst_executed.avg.per_cycle_elapsed', 'ipc_elapsed'),
    ('l1tex__t_sector_hit_rate.pct', 'l1_hit_rate_pct'),
    ('lts__t_sector_hit_rate.pct', 'l2_hit_rate_pct'),
    ('sm__cycles_elapsed.avg.per_second', 'sm_frequency_per_second'),
    ('sm__cycles_elapsed.avg', 'sm_cycles_elapsed'),
]

summary = []
for metric, label in selected:
    v, u = get(metric)
    summary.append((label, metric, v, u))

dur_val, dur_unit = get('gpu__time_duration.sum')
dur_us = float(dur_val)
if dur_unit == 'ns':
    dur_us = dur_us / 1e3
elif dur_unit == 'ms':
    dur_us = dur_us * 1e3
elif dur_unit == 's':
    dur_us = dur_us * 1e6
fp64_gflops = (2.0 * NNZ) / (dur_us * 1e-6) / 1e9

details = open('results/ncu_details.txt', errors='replace').read()
details_flat = re.sub(r'\s+', ' ', details)
m_peak = re.search(r'workload achieved \d+% of this device\'s FP32 peak performance and (\d+)% of its FP64 peak performance', details_flat)
fp64_peak_pct = m_peak.group(1) if m_peak else ''
m_pipe = re.search(r'FP64 is the highest-utilized pipeline \(([0-9.]+)%\)', details_flat)
fp64_pipe_note = m_pipe.group(1) if m_pipe else ''
m_inst = re.search(r'This kernel executes (\d+) fused and (\d+) non-fused FP64 instructions', details_flat)
fp64_fused = m_inst.group(1) if m_inst else ''
fp64_nonfused = m_inst.group(2) if m_inst else ''

with open('results/ncu_summary.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['metric', 'value', 'unit'])
    w.writerow(['dimX', DIMX, ''])
    w.writerow(['nnz', NNZ, ''])
    w.writerow(['spmv_flops_2nnz', 2 * NNZ, 'FLOP'])
    w.writerow(['fp64_gflops_2nnz_over_duration', f'{fp64_gflops:.4f}', 'GFLOP/s'])
    for label, metric, v, u in summary:
        w.writerow([label, v, u])
    w.writerow(['fp64_peak_percent_from_roofline', fp64_peak_pct, '%'])
    w.writerow(['fp64_pipe_active_percent_from_note', fp64_pipe_note, '%'])
    w.writerow(['fp64_fused_instructions_from_note', fp64_fused, ''])
    w.writerow(['fp64_nonfused_instructions_from_note', fp64_nonfused, ''])

with open('results/ncu_summary.txt', 'w') as f:
    f.write('Nsight Compute summary: cuSPARSE csrmv_v3_kernel SpMV at dimX=1048576\n')
    f.write('(second SpMV call, --launch-skip 1, --clock-control none)\n')
    f.write(f'nnz = {NNZ}, FLOP per SpMV = 2*nnz = {2*NNZ}\n')
    f.write(f'FP64 GFLOP/s (2*nnz / duration) = {fp64_gflops:.4f}\n')
    for label, metric, v, u in summary:
        f.write(f'{label} = {v} {u}  [{metric}]\n')
    if fp64_peak_pct:
        f.write(f"roofline: workload achieved {fp64_peak_pct}% of FP64 peak performance\n")
    if fp64_pipe_note:
        f.write(f'FP64 pipeline utilization = {fp64_pipe_note}% of elapsed cycles\n')
    if fp64_nonfused:
        f.write(f'FP64 instructions: {fp64_fused} fused, {fp64_nonfused} non-fused\n')
print(open('results/ncu_summary.txt').read())
EOF

echo '=== Bonus.2: Nsight Systems UM page-fault tracing (dimX=1048576, nsteps=100) ==='
for PF in 1 0; do
  if [ "$PF" = 1 ]; then NAME=on; else NAME=off; fi
  nsys profile --trace=cuda \
      --cuda-um-gpu-page-faults=true --cuda-um-cpu-page-faults=true \
      --stats=true -f true -o "results/nsys_prefetch_$NAME" \
      ./heat 1048576 100 "$PF" > "results/nsys_prefetch_${NAME}_stats.txt" 2>&1
  rm -f "results/nsys_prefetch_${NAME}.sqlite"
done

python3 - <<'EOF'
import csv
import re

def parse_um(path):
    text = open(path, errors='replace').read()
    res = {}
    m = re.search(r'^RESULT,(.+)$', text, re.M)
    if m:
        cols = ['dimX', 'nsteps', 'iters', 'prefetch', 'spmv_ms_total',
                'first_spmv_ms', 'loop_ms', 'gflops', 'rel_error', 'rel_error_tmpl']
        for k, v in zip(cols, m.group(1).split(',')):
            res[k] = v
    # Find the um_total_sum table and read its single data row using the
    # fixed-width dash separator line. With prefetching the table is empty
    # (no UM page faults/migrations), so the values default to 0.
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if 'Total HtoD Migration Size (MB)' in line:
            header = lines[i]
            sep = lines[i + 1]
            data = lines[i + 2]
            cols = re.findall(r'-+', sep)
            starts = [m.start() for m in re.finditer(r'-+', sep)]
            names = [header[s:e].strip() for s, e in
                     zip(starts, [s + len(c) for s, c in zip(starts, cols)])]
            values = [data[s:s + len(c)].strip() for s, c in zip(starts, cols)]
            for n, v in zip(names, values):
                res[n] = v
            break
    for k in ['Total CPU Page Faults', 'Total GPU PageFaults',
              'Total HtoD Migration Size (MB)',
              'Total DtoH Migration Size (MB)']:
        if not res.get(k):
            res[k] = '0'
    # Count the unified HtoD memcpy events (the prefetch copies or on-demand
    # page migrations) from the cuda_gpu_mem_size_sum table.
    for i, line in enumerate(lines):
        if "Executing 'cuda_gpu_mem_size_sum'" in line:
            for l in lines[i + 1:i + 15]:
                if '[CUDA memcpy Unified Host-to-Device]' in l:
                    parts = l.split()
                    res['Unified HtoD memcpy MB'] = parts[0]
                    res['Unified HtoD memcpy count'] = parts[1]
                    break
            break
    return res

rows = []
for pf, name, path in [
    (1, 'on', 'results/nsys_prefetch_on_stats.txt'),
    (0, 'off', 'results/nsys_prefetch_off_stats.txt'),
]:
    r = parse_um(path)
    r['prefetch'] = pf
    rows.append(r)

keys = ['prefetch',
        'Total CPU Page Faults', 'Total GPU PageFaults',
        'Total HtoD Migration Size (MB)', 'Total DtoH Migration Size (MB)',
        'Unified HtoD memcpy count', 'Unified HtoD memcpy MB',
        'iters', 'spmv_ms_total', 'first_spmv_ms', 'loop_ms', 'gflops', 'rel_error',
        'rel_error_tmpl']
with open('results/nsys_summary.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(keys)
    for r in rows:
        w.writerow([r.get(k, '') for k in keys])
print(open('results/nsys_summary.csv').read())
EOF

echo '=== done ==='
