#!/usr/bin/env bash
set -euo pipefail

# Run from /content/Q3 in a Colab T4 session.
mkdir -p results

{
  echo '=== nvidia-smi ==='
  nvidia-smi
  echo
  echo '=== nvcc --version ==='
  nvcc --version
  echo
  echo '=== ncu --version ==='
  if command -v ncu >/dev/null 2>&1; then
    ncu --version
  else
    echo 'ncu is not installed'
  fi
} > results/environment.txt 2>&1

echo '=== Build (sm_75 / T4) ==='
nvcc -O3 -lineinfo -arch=sm_75 bfs.cu -o bfs

echo '=== Single runs (report screenshots) ==='
./bfs grid | tee results/run_grid.txt
./bfs rmat | tee results/run_rmat.txt

echo '=== Verbose runs (select largest frontier) ==='
./bfs grid -v | tee results/levels_grid.txt
./bfs rmat -v | tee results/levels_rmat.txt

maxfrontier_launch() {
  local levels_file=$1
  awk '/^MAXFRONTIER launch [0-9]+ / { launch=$3 } END { if (launch != "") print launch }' "$levels_file"
}

grid_launch=$(maxfrontier_launch results/levels_grid.txt)
rmat_launch=$(maxfrontier_launch results/levels_rmat.txt)
if [[ ! $grid_launch =~ ^[1-9][0-9]*$ || ! $rmat_launch =~ ^[1-9][0-9]*$ ]]; then
  echo 'ERROR: could not parse a valid MAXFRONTIER launch from the verbose output.' >&2
  exit 1
fi
printf 'Profiling launch: grid=%s, rmat=%s\n' "$grid_launch" "$rmat_launch"

echo '=== Ten-run medians ==='
./bfs grid 10 | tee results/median_grid.txt
./bfs rmat 10 | tee results/median_rmat.txt

profile_input() {
  local input=$1
  local launch=$2
  local output="results/ncu_${input}.txt"
  local -a ncu_args=(
    --kernel-name bfsLevelKernel
    --launch-skip "$((launch - 1))"
    --launch-count 1
    --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,lts__t_sector_hit_rate.pct
  )
  # Colab does not support clock control; opt in only on restricted school GPUs.
  if [[ ${NCU_CLOCK_CONTROL:-} == none ]]; then
    ncu_args+=(--clock-control none)
  fi

  if ! command -v ncu >/dev/null 2>&1; then
    echo "WARNING: ncu is not installed; skipping profiling for ${input}." | tee "$output"
    return 0
  fi
  echo "=== Nsight Compute: ${input}, launch ${launch} ==="
  if ncu "${ncu_args[@]}" ./bfs "$input" 2>&1 | tee "$output"; then
    # Second pass in CSV form; this is what the table below is parsed from.
    ncu "${ncu_args[@]}" --csv ./bfs "$input" > "results/ncu_${input}.csv" 2>&1 || true
    return 0
  fi
  echo "WARNING: ncu failed for ${input}; continuing with other results." | tee -a "$output"
  return 0
}

profile_input grid "$grid_launch"
profile_input rmat "$rmat_launch"

# ncu --csv prints one row per metric with quoted fields (values may contain
# thousands separators) and a header row naming the columns. The unit and the
# value are the last two quoted fields of a metric row, so read them positionally
# from the end instead of relying on a column index or on gawk's FPAT.
metric_field() {
  local file=$1
  local metric=$2
  local line fields unit value
  local -a parts
  [[ -f $file ]] || { printf 'NA|'; return 0; }
  line=$(grep -F "\"${metric}\"" "$file" | head -n 1 || true)
  [[ -n $line ]] || { printf 'NA|'; return 0; }
  fields=$(printf '%s\n' "$line" | grep -o '"[^"]*"' || true)
  mapfile -t parts <<< "$fields"
  local n=${#parts[@]}
  if (( n < 2 )); then printf 'NA|'; return 0; fi
  unit=${parts[n - 2]//\"/}
  value=${parts[n - 1]//\"/}
  value=${value//,/}
  printf '%s|%s' "$value" "$unit"
}

metric_value() { local raw; raw=$(metric_field "$1" "$2"); printf '%s' "${raw%%|*}"; }
metric_unit() { local raw; raw=$(metric_field "$1" "$2"); printf '%s' "${raw##*|}"; }

# Convert a reported duration to microseconds; missing or unknown units become NA.
duration_us() {
  local file=$1 value unit
  value=$(metric_value "$file" gpu__time_duration.sum)
  unit=$(metric_unit "$file" gpu__time_duration.sum)
  if [[ ! $value =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    printf 'NA'
    return 0
  fi
  case "$unit" in
    ns|nsecond)  awk -v v="$value" 'BEGIN { printf "%.3f", v / 1000 }' ;;
    us|usecond)  awk -v v="$value" 'BEGIN { printf "%.3f", v }' ;;
    ms|msecond)  awk -v v="$value" 'BEGIN { printf "%.3f", v * 1000 }' ;;
    s|second)    awk -v v="$value" 'BEGIN { printf "%.3f", v * 1000000 }' ;;
    *)           printf 'NA' ;;
  esac
}

csv_value() {
  local value=$1
  value=${value//[[:space:]]/}
  if [[ -z $value || $value == NA || $value == N/A ]]; then
    printf 'NA'
  else
    printf '%s' "$value"
  fi
}

sectors_per_request() {
  local sectors=$1 requests=$2
  if [[ $sectors =~ ^[0-9]+([.][0-9]+)?$ && $requests =~ ^[0-9]+([.][0-9]+)?$ ]] &&
     awk -v requests="$requests" 'BEGIN { exit !(requests > 0) }'; then
    awk -v sectors="$sectors" -v requests="$requests" 'BEGIN { printf "%.3f", sectors / requests }'
  else
    printf 'NA'
  fi
}

metrics_file=results/metrics.csv
printf 'input,launch,duration_us,dram_bytes_read,dram_bytes_read_unit,dram_throughput_pct,load_sectors_per_request,l2_hit_rate_pct\n' > "$metrics_file"

write_metric_row() {
  local input=$1 launch=$2 file="results/ncu_${1}.csv"
  local sectors requests
  sectors=$(csv_value "$(metric_value "$file" l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum)")
  requests=$(csv_value "$(metric_value "$file" l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum)")
  printf '%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$input" "$launch" "$(duration_us "$file")" \
    "$(csv_value "$(metric_value "$file" dram__bytes_read.sum)")" \
    "$(csv_value "$(metric_unit "$file" dram__bytes_read.sum)")" \
    "$(csv_value "$(metric_value "$file" dram__throughput.avg.pct_of_peak_sustained_elapsed)")" \
    "$(sectors_per_request "$sectors" "$requests")" \
    "$(csv_value "$(metric_value "$file" lts__t_sector_hit_rate.pct)")" >> "$metrics_file"
}

write_metric_row grid "$grid_launch"
write_metric_row rmat "$rmat_launch"
echo '=== Metrics (also saved to results/metrics.csv) ==='
cat "$metrics_file"
echo '=== All available results are in results/ ==='
