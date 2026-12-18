# HW4 - Assignment Group 40

Members: Yuanyu Zhang, Hongen Wang, Xinyang Li

The [group report](HW4_Group40.pdf) covers thread scheduling, CUDA streams, and the Bonus on NVIDIA
libraries and Unified Memory. To rebuild it, run
`latexmk -pdf -jobname=HW4_Group40 report.tex` in this directory.

## Layout

```
README.md                 this file
report.tex                report source
kth-logo.png              cover logo
Q1/
    q1_picture.cu         pixel doubling, warp counting and pixel checks
    a4_Q1.ipynb           Colab runner, calculations and saved outputs
    sync_results.py       transfers source and retrieves results when files are saved
    results/              warp_counts.csv and verification.txt from Colab
Q2/
    matmul_streams.cu     1-stream original, row segments, tiles and validation
    run_local.sh          builds, validates, sweeps and profiles
    plot_q2.py            charts and Nsight Systems overlap table
    results/              output of run_local.sh and Nsight Systems GUI screenshots
Bonus/
    heat.cu               1D heat equation with cuSPARSE, cuBLAS and Unified Memory
    run_colab.sh          builds, benchmarks, profiles and summarizes on Colab
    plot_results.py       charts from the CSVs
    results/              output of run_colab.sh
```

## Question 1: Thread scheduling and execution efficiency

1. Open the repository in VS Code and allow its automatic tasks.
2. Open [a4_Q1.ipynb](Q1/a4_Q1.ipynb), select a Colab T4 GPU and choose **Run All**.
3. After `PASS`, save the notebook. The sync task copies [warp_counts.csv](Q1/results/warp_counts.csv)
   and [verification.txt](Q1/results/verification.txt) into `a4/Q1/results/`.

Edit [q1_picture.cu](Q1/q1_picture.cu) to change the CUDA program. The sync task updates
the copy sent to Colab. If automatic tasks are disabled, run `python Q1/sync_results.py --watch`
from `a4/` before starting the notebook.

| Image (width × height) | Grid (blocks) | Total warps | Divergent warps |
|---|---|---:|---:|
| 800 × 600 | 13 × 38 | 15,808 | 0 |
| 600 × 800 | 10 × 50 | 16,000 | 800 |
| 600 × 899 | 10 × 57 | 18,240 | 899 |

Every row of a block has 64 threads, or two warps. Each thread records 1 if it has a
pixel and 0 otherwise. The CPU adds the flags in groups of 32. A sum of 0 means every
thread skips the write. A sum of 32 means every thread writes. Any other sum means the
warp diverges.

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

## Bonus: cuSPARSE, cuBLAS and Unified Memory

### What the code does

`Bonus/heat.cu` completes the official heat-equation template. It allocates `temp`, `tmp`, `A`,
`AColIndx` and `ARowPtr` with `cudaMallocManaged`, builds the CSR three-point stencil of
`3 * dimX - 6` non-zeros (the first and last rows are empty) and sets `ARowPtr[0] = 0`, which the
template omitted. Each time step computes `tmp = A * temp` with the generic `cusparseSpMV` API
(the legacy `csrmv` routines no longer exist in CUDA 12), `temp = alpha * tmp + temp` with
`cublasDaxpy`, and `||tmp||` with `cublasDnrm2`, exiting early if the norm drops below `1e-4`.
The exact solution is the linear profile from 200 to 300, generated with `thrust::sequence`, and
the printed relative error follows the official definition in the assignment PDF, `||temp - exact|| / ||exact||`;
the template's commented variant, `||temp - exact|| / ||temp||`, is also printed as `rel_error_tmpl`.

Every SpMV is timed with CUDA events; the first call is reported separately and excluded from the
mean because it carries the lazy library setup. The program also reports the total loop time,
iterations performed, GFLOP/s (`2 * nnz` FLOP per SpMV) and a machine-readable `RESULT` line.
When `cudaDevAttrConcurrentManagedAccess` is set and `prefetch=1` (the default), `A` is prefetched
to the host before `matrixInit`, then all five arrays are prefetched to the GPU before the loop.
Passing `0` disables prefetching so the page-fault behaviour can be compared.

```bash
./heat <dimX> <nsteps> [prefetch=1]
```

`run_colab.sh` writes the Bonus.1 (`dimX` sweep, `nsteps=1000`, three runs), Bonus.3 (`nsteps`
sweep at `dimX=1024`), Bonus.4 (prefetch on/off at `nsteps=100`, three runs) and Bonus.2
(Nsight Compute profile of the SpMV kernel and Nsight Systems Unified Memory page-fault traces)
results into `results/`. `plot_results.py` turns the CSVs into the three report figures.

The report answers the four official Bonus questions in `description.md` in order: SpMV FLOPS at
`dimX` 1024, 2048, 4096 and 8192; the Nsight Compute Roofline Analysis and Compute Workload
Analysis (`Bonus/results/ncu_details.txt`); relative error versus `nsteps` at `dimX=1024`; and
Unified Memory prefetching with Nsight Systems page-fault metrics (`Bonus/results/nsys_summary.csv`).

### Environment

Tesla T4 on Google Colab (compute capability 7.5, 40 SMs, driver 580.82.07), CUDA 13.0,
cuSPARSE 12.6.3, cuBLAS 13.1.1, Nsight Compute 2025.3.1, Nsight Systems 2025.3.1. Nsight Compute
runs with `--clock-control none` because the GPU clocks cannot be locked on Colab.

### How to reproduce

From `a4/`, using the `colab` CLI. The remote results directory must exist before uploading,
because `colab upload` fails with HTTP 500 when the target directory is missing:

```bash
colab new -s bonus40 --gpu T4
colab ssh -s bonus40 -- 'mkdir -p /content/Bonus/results'
colab upload -s bonus40 Bonus/heat.cu /content/Bonus/heat.cu
colab upload -s bonus40 Bonus/run_colab.sh /content/Bonus/run_colab.sh
colab upload -s bonus40 Bonus/plot_results.py /content/Bonus/plot_results.py
colab ssh -s bonus40 -- 'cd /content/Bonus && bash run_colab.sh > results/run_colab.log 2>&1 && python3 plot_results.py'
```

Download the results and stop the session:

```bash
mkdir -p Bonus/results
for f in bonus1_gflops.csv bonus1_gflops.png bonus1_mean.csv \
         bonus3_relative_error.csv bonus3_relative_error.png \
         bonus4_prefetch.csv bonus4_prefetch.png bonus4_prefetch_mean.csv \
         environment.txt ncu_details.txt ncu_raw.csv ncu_run_log.txt \
         ncu_spmv_1048576.ncu-rep ncu_summary.csv ncu_summary.txt \
         nsys_prefetch_off.nsys-rep nsys_prefetch_off_stats.txt \
         nsys_prefetch_on.nsys-rep nsys_prefetch_on_stats.txt \
         nsys_summary.csv run_colab.log run_log.txt; do
    colab download -s bonus40 "/content/Bonus/results/$f" "Bonus/results/$f"
done
colab stop -s bonus40
```

Local compile check with the Nix CUDA shell (from `a4/Bonus/`):

```bash
NIXPKGS_ALLOW_UNFREE=1 nix-shell -p cudaPackages.cuda_nvcc cudaPackages.cuda_cudart \
  cudaPackages.libcublas cudaPackages.libcusparse cudaPackages.cccl --run \
  'nvcc -O3 -lineinfo -arch=sm_75 heat.cu -o /tmp/heat_local -lcublas -lcusparse'
```
