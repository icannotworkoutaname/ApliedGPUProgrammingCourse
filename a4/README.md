# HW4 - Assignment Group 40

Members: Yuanyu Zhang, Hongen Wang, Xinyang Li

The [group report](HW4_Group40.pdf) covers question 2, CUDA streams. To rebuild it, run
`latexmk -pdf -jobname=HW4_Group40 report.tex` in this directory.

## Layout

```
README.md                 this file
report.tex                report source
kth-logo.png              cover logo
Q2/
    matmul_streams.cu     1-stream original, row segments, tiles and validation
    run_local.sh          builds, validates, sweeps and profiles
    plot_q2.py            charts and Nsight Systems overlap table
    results/              output of run_local.sh
```

## Question 2: CUDA Streams

### What the code does

`Q2/matmul_streams.cu` computes `C = A * B` for `M x M` float matrices with the naive kernel of
Assignment 1.

```
./matmul_streams M [-m base|rows|tiles] [-s size] [-n nstreams] [-o breadth|depth] [-r reps] [-c]
```

1. `-m` version, default `rows`:
   1. `base`: the original, one stream.
   2. `rows`: A is cut into segments of `S` rows, assigned to the streams round-robin.
   3. `tiles`: C is cut into `T x T` tiles; B is copied in column panels, so the first kernel
      does not wait for the whole B.
2. `-s` segment rows or tile edge, default 256
3. `-n` number of streams, default 4
4. `-o` issue order, default `breadth`
5. `-r` timed repetitions after one warm-up, default 3; the median is printed
6. `-c` validate against a CPU reference and the 1-stream result

The program prints one CSV header and one CSV row.

### Environment

RTX 3060 Laptop GPU (compute capability 8.6), WSL2 Ubuntu 24.04 on Windows 11, driver 566.36,
CUDA 12.6.85, Nsight Systems 2026.6.1.

### How to reproduce

```bash
bash Q2/run_local.sh             # everything, about 40 minutes
bash Q2/run_local.sh check       # one step only: check | sweep | nsys | plots
```

The steps write to `Q2/results/`:

1. `check`: `correctness.csv`, validation for M = 1024 to 8192 (Q2.1, Q2.4)
2. `sweep`: `sweep.csv`, three interleaved rounds of all configurations, and `gpu_clocks.csv`
3. `nsys`: `nsys_*.nsys-rep` profiles, `timeline_*.png` and `nsys_overlap.txt` (Q2.2, Q2.4)
4. `plots`: `summary.csv`, `best.csv` and the charts `q2_bars_*.png`, `q2_tuning_*.png`
   (Q2.3, Q2.4)

The `gui_*.png` timelines in the report are screenshots of the `.nsys-rep` files in the Nsight
Systems GUI. For another GPU or install path, set `ARCH`, `CUDA_BIN` and `NSYS`, for example
`ARCH=sm_75 CUDA_BIN=/usr/local/cuda/bin NSYS=nsys bash Q2/run_local.sh`.

A single run by hand:

```bash
cd Q2
nvcc -O3 -arch=sm_86 -Xcompiler -fopenmp matmul_streams.cu -o matmul_streams
./matmul_streams 4096 -m base                  # original, 1 stream
./matmul_streams 4096 -m rows  -s 256          # 4 streams, segments of 256 rows
./matmul_streams 4096 -m tiles -s 512 -c       # 4 streams, 512 x 512 tiles, validated
```
