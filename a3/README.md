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
