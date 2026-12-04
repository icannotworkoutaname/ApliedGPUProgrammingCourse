# HW3 - Assignment Group 40

Members: Yuanyu Zhang, Hongen Wang, Xinyang Li

Code and steps to reproduce the answers of HW3. `report.tex` is the source of the report (`HW3_Group40.pdf`).

## Layout

```
README.md                 this file
report.tex                report source
kth-logo.png              cover logo
Q1/                       Histogram with shared memory and atomics
    histogram.cu          the completed course template
    run_local.sh          builds, runs and profiles everything used in the report
    plot_histograms.py    histogram bar charts and the kernel version chart
    results/              output of run_local.sh
Q3/                       Breadth-first search with a sparse CSR representation
    graph.h               fixed graph inputs and the CPU reference BFS
    bfs.cu                the completed course template
    bfs_template.cu       pristine course skeleton
    run_colab.sh          builds, runs and profiles everything used in the report
    make_figures.py       renders the captured BFS output as terminal images
    results/              captured runs, medians, frontiers and profiler output
        screenshots/      terminal images used in the report
```

---

## Question 1: Histogram with Shared Memory and Atomics

### What the code does

`Q1/histogram.cu` keeps the structure of the template. It fills the input with `N` random values in
`[0, 4095]`, builds the reference histogram on the CPU (saturated at 127), runs the two kernels and
compares all 4096 bins with the reference.

```
./histogram <N> [-d uniform|normal] [-v 0..4] [-b blockSize] [-r reps] [-o bins.csv]
```

- `-d` value distribution, default `uniform`. `normal` has mean 2048 and standard deviation 512;
  values outside `[0, 4095]` are drawn again. The seed is fixed, so every run sees the same input.
- `-v` histogram kernel version, default 3 (the final one):
  - 0: one global `atomicAdd` per element, no shared memory
  - 1: private histogram in shared memory, every block merges all 4096 bins into global memory
  - 2: as 1, but empty bins are not merged
  - 3: as 2, with a grid-stride loop and the grid capped at the number of resident blocks
    (`cudaOccupancyMaxActiveBlocksPerMultiprocessor` x number of SMs, 150 on the RTX 3060 Laptop GPU)
  - 4: as 3, reading the input as `uint4`
- `-b` threads per block of the histogram kernel, default 256
- `-r` timed repetitions after one warm-up, default 20
- `-o` write the GPU histogram as `bin,count` CSV

`convert_kernel` runs with one thread per bin (16 blocks of 256 threads) and sets every bin above 127 to 127.

The program prints the launch configuration, the validation result, the CUDA event times and the
number of global reads, writes and atomics of the run (line `Ops:`). The global atomics of the merge
step depend on the data. The program counts them on the host by walking the input in the same
order as the kernel assigns it to blocks.

### Environment

The same machine as Q1 of HW2: an RTX 3060 Laptop GPU (compute capability 8.6, 30 SMs) under WSL2
Ubuntu 24.04 on Windows 11, driver 566.36, with CUDA 12.6.85, Nsight Compute 2024.3.2 and
Nsight Systems 2026.6.1. See the HW2 README for the two setup steps
(GPU performance counters for Nsight Compute, and the newer Nsight Systems CLI under WSL2).

### How to reproduce

```bash
bash Q1/run_local.sh
```

The whole script takes about 40 minutes, almost all of it in the Nsight Systems sweeps. It writes to `Q1/results/`:

- `run_<dist>_<N>.txt`, `bins_<dist>_<N>.csv`: program output and GPU histogram for N = 1024, 10240,
  102400 and 1024000 with the final kernel (report question 6)
- `histogram_uniform.png`, `histogram_normal.png`: bar charts of these histograms (question 6)
- `ops.txt`: global reads, writes and atomics of one run for every version and length (questions 2 and 3)
- `ncu_op_counts.txt`: warp-level instruction counts from Nsight Compute, used to check `ops.txt`
- `sweep_versions.txt`, `sweep_versions.png`: kernel time of every version for N = 1024 to 10240000,
  median of 51 launches measured with Nsight Systems (question 1)
- `sweep_blocks.txt`: kernel time of version 3 per block size (question 1)
- `ncu_1024_<dist>.txt`, `ncu_1024_<dist>_full.ncu-rep`, `ncu_1024_summary.txt`: Nsight Compute results for
  N = 1024, including Shared Memory Configuration Size and Achieved Occupancy (question 7)
- `environment.txt`: GPU, driver and tool versions

`Q1/results/screenshots/` holds terminal screenshots used in the report, taken from these commands
(run in `~/hw3q1`, where `run_local.sh` builds the program):

- `q1_output_1024000.png`: `./histogram 1024000 -d normal`
- `q1_ncu_1024_launch.png`, `q1_ncu_1024_occupancy.png`:
  `ncu --kernel-name histogram_kernel --launch-skip 1 --launch-count 1 --section LaunchStats ./histogram 1024 -r 1`,
  and the same with `--section Occupancy`

The kernel times printed by the program are CUDA event times. Under WSL2 they mostly measure launch
overhead and were not used in the report.

Paths and the GPU architecture can be changed with environment variables, for example
`ARCH=sm_75 CUDA_BIN=/usr/local/cuda/bin NSYS=/path/to/nsys bash Q1/run_local.sh`.

A single run by hand:

```bash
cd Q1
nvcc -O3 -lineinfo -arch=sm_86 histogram.cu -o histogram
./histogram 1024000                           # uniform input, final kernel
./histogram 1024000 -d normal -o bins.csv     # normal input, save the histogram
./histogram 1024000 -v 0                      # global atomics only
python3 plot_histograms.py results            # redraw the figures from results/
```

---

## Question 3: BFS with Sparse Representation

### What the code does

`Q3/bfs.cu` completes the course template for level-synchronous BFS on a CSR graph. Each kernel
launch assigns one thread to each vertex, with 256 threads per block and `ceil(V / 256)` blocks. A
thread expands its neighbours only when its vertex is on the current frontier. An unvisited neighbour
receives `curLevel + 1`, and a global `changed` flag records whether the level discovered anything.

No atomic operations are needed. Threads that discover the same unvisited vertex in one launch write
the same level, aligned 4-byte stores are not torn, and every write to `changed` writes 1. The host
clears `changed`, launches one kernel per level, and copies the flag back before deciding whether to
continue. The final GPU levels are compared with the CPU reference in `graph.h`.

```
./bfs <grid|rmat> [runs] [-v]
```

- `grid` is a 1024 by 1024 grid graph; `rmat` is the fixed R-MAT graph from `graph.h`.
- `runs` is the number of timed CPU/GPU repetitions, default 1. The program prints the median.
- `-v` prints the frontier size at every level and the `MAXFRONTIER` launch used for profiling.
- GPU time is measured with CUDA events around the complete level loop, including the per-level
  `cudaMemset`, kernel launch and device-to-host copy of `changed`.

### Environment

The captured results come from a Google Colab Tesla T4 (compute capability 7.5, 15 GB) with CUDA
13.0, driver 580.82.07 and Nsight Compute 2025.3.1. The binary is built for `sm_75`. Colab does not
support Nsight Compute clock control, so the Colab commands do not pass `--clock-control none`.

### How to reproduce

Start a T4 session and transfer the sources with the `colab` CLI:

```bash
colab new -s q3 --gpu T4
colab exec -s q3                     # python: os.makedirs("/content/Q3/results", exist_ok=True)
colab upload -s q3 graph.h      /content/Q3/graph.h
colab upload -s q3 bfs.cu       /content/Q3/bfs.cu
colab upload -s q3 run_colab.sh /content/Q3/run_colab.sh
colab exec -s q3 --timeout 600        # python: subprocess.run("cd /content/Q3 && bash run_colab.sh", shell=True)
colab download -s q3 /content/Q3/results/<file> results/<file>
```

`colab exec` has a 30 s default silence timeout, so pass `--timeout` (or start the script with
`nohup` and poll `run.log`) for the profiling part.

The script builds `bfs`, captures the two single runs and the verbose frontier runs, measures
10-run medians, selects the largest-frontier launch for each input, and profiles one
`bfsLevelKernel` launch with Nsight Compute. It then repeats each profile with `--csv` and parses
`results/metrics.csv`.

On a school GPU that requires clock control, run the same script as
`cd /content/Q3 && NCU_CLOCK_CONTROL=none bash run_colab.sh`.

The report figures are rendered from the captured output:

```bash
python3 make_figures.py
```

This script needs Python 3, `ffmpeg` with the `drawtext` filter, and a monospace font. It reads
`results/run_grid.txt` and `results/run_rmat.txt` and writes the two PNGs under
`results/screenshots/`.

### Results

`Q3/results/` contains:

- `environment.txt`: `nvidia-smi`, `nvcc --version` and `ncu --version` output
- `run_grid.txt`, `run_rmat.txt`: single-run output used for the report figures
- `median_grid.txt`, `median_rmat.txt`: 10-run CPU/GPU times and medians
- `levels_grid.txt`, `levels_rmat.txt`: per-level frontier sizes from the CPU reference, plus the
  `MAXFRONTIER launch ...` line used to pick the profiled launch (launch 1024 for `grid` and launch 3
  for `rmat`)
- `ncu_grid.txt`, `ncu_rmat.txt`: human-readable Nsight Compute reports for the selected launches
- `ncu_grid.csv`, `ncu_rmat.csv`: raw CSV output from the second profiling passes
- `metrics.csv`: parsed duration, DRAM bytes and throughput, load sectors per request, and L2 hit rate
- `screenshots/q3_output_grid.png`, `screenshots/q3_output_rmat.png`: terminal-style renderings of the
  two captured single-run outputs
