# HW3 - Assignment Group 40

Members: Yuanyu Zhang, Hongen Wang, Xinyang Li

The [group report](HW3_Group40.pdf) covers histogram, reduction, breadth-first search and the Tensor Core bonus. To rebuild it from this directory, run `latexmk -pdf -jobname=HW3_Group40 report.tex`. Run `latexmk -c -jobname=HW3_Group40 report.tex` afterwards to remove the auxiliary files and keep the PDF. [LaTeX source](report.tex)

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
Q2/                       Sum reduction with global atomics and a shared tree
    hw3_reduction_template.cu  CPU reference and both CUDA kernels
    hw3_Q2.ipynb          executed Colab notebook, chart and Nsight profile
    sync_results.py       copies the saved notebook export into results/
    results/              raw timings, kernel medians, bar chart and profile
Q3/                       Breadth-first search with a sparse CSR representation
    graph.h               fixed graph inputs and the CPU reference BFS
    bfs.cu                the completed course template
    bfs_template.cu       pristine course skeleton
    run_colab.sh          builds, runs and profiles everything used in the report
    make_figures.py       renders the captured BFS output as terminal images
    results/              captured runs, medians, frontiers and profiler output
        screenshots/      terminal images used in the report
Bonus/                    Tensor Core matrix multiplication
    gemm_wmma.cu          tiled FP64 baseline, input conversion and WMMA kernel
    hw3_Bonus.ipynb       executed Colab notebook with validation and timing
    results/              exported five-case benchmark CSV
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

## Question 2: Sum Reduction

Open the [Q2 notebook](Q2/hw3_Q2.ipynb) on a Colab GPU and select **Run All**. The notebook stages and compiles the [completed course template](Q2/hw3_reduction_template.cu). Change `N` in the correctness cell for a custom length. The fixed sweep runs both kernels on ten lengths from 512 to 262,144, with one warm-up and five measurements per kernel and length.

The CPU draws FP32 values in `[0,1)` and sums them in FP64. The baseline uses one global atomic per element. The optimized version uses a 256-element FP32 shared array and one global FP64 atomic per block. The saved run checks both kernels on a partial block and at lengths 0, 1, 255, 256 and 257.

At 262,144 elements on the Tesla T4, the shared kernel took **12.800 µs**, compared with **524.800 µs** for the atomic baseline. The CPU took **756.318 µs** and the full GPU path took **362.441 µs**. This gives **59.09×** over the CPU for the kernel alone and **2.09×** including input transfer, reset, launch and result readback. Nsight Compute measured **32,768 bytes of shared memory configured per SM** and **85.05% achieved occupancy**.

Run the final export cell and save the notebook. The workspace task **Q2: Sync saved Colab results** copies the five exported files into `Q2/results/`. To extract them directly from a saved notebook, run `python Q2/sync_results.py` from `a3/`.

The notebook also preserves an earlier four-kernel experiment in a folded appendix. Its shuffle and two-input timings are discussed separately in the report.

- Individual measurements, with CPU and GPU sums and all three timing scopes, are in [timings.csv](Q2/results/timings.csv). The [kernel medians](Q2/results/kernel_medians.csv) compare the two GPU kernels.
- The [bar chart](Q2/results/cpu_gpu_times.png) is the figure used in the report. The [Nsight log](Q2/results/ncu.txt) and [profile metrics](Q2/results/profile_metrics.csv) cover the largest shared-tree launch.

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

## Bonus: Tensor Core Matrix Multiplication

Choose a Colab T4 GPU, open the [Bonus notebook](Bonus/hw3_Bonus.ipynb), run all cells and save it. The notebook stages and compiles [gemm_wmma.cu](Bonus/gemm_wmma.cu) automatically. The 8192 case performs the full FP64 CPU multiplication and checks every output. The console prints the size as each run starts.

- **Rectangular product.** Run `./gemm_wmma 1024 2048 1024 32`. The output grid has 4096 tiles and each warp takes 128 steps along K. The notebook repeats with 128 and 256 threads per block, checking full outputs at all three settings.
- **Tensor utilization.** Nsight Compute measures one warm WMMA launch for each block size. The profiler-only command uses the optional final argument `profile`. The notebook exports the counter name, active percentage and three raw NCU logs.
- **Square sweep.** For 512, 1024, 2048, 4096 and 8192, timings cover the single-threaded CPU reference, global-memory FP64 `gemm()`, tiled FP64 GEMM and mixed FP16/FP32 WMMA. The chart compares CPU, `gemm()` and WMMA. Accuracy uses maximum absolute and relative errors against every CPU reference element.

The final cell exports `rectangle.csv`, `tensor_profile.csv`, `square.csv`, `square_runtime.png` and the three profiler logs. Extract the ZIP under `Bonus/results/`. The earlier [five-case smoke test](Bonus/results/wmma_results.csv) is retained separately from the required size sweep.

In the [block-size profile](Bonus/results/tensor_profile.csv), tensor-active percentages at 32, 128 and 256 threads were 5.86%, 5.87% and 5.87%. The [rectangular measurements](Bonus/results/rectangle.csv) include a complete CPU comparison for every configuration. At 8192, WMMA was **9.48×** faster than conventional GPU GEMM and the maximum element-wise relative error was **0.01137%**. [Square timings and errors](Bonus/results/square.csv) · [Runtime bar chart](Bonus/results/square_runtime.png)
