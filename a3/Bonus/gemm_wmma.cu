// Usage: ./gemm_wmma M K N [threads_per_block] [profile]
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace wmma = nvcuda::wmma;
constexpr int TILE = 16;

// Assignment 2 global-memory GEMM: one thread computes one output element.
__global__ void gemm(const double* A, const double* B, double* C, int K, int N) {
    size_t i = blockIdx.y * TILE + threadIdx.y, j = blockIdx.x * TILE + threadIdx.x;
    double sum = 0.0;
    for (int k = 0; k < K; ++k) sum += A[i * K + k] * B[size_t(k) * N + j];
    C[i * N + j] = sum;
}

// Assignment 2's shared-memory tiled GEMM, specialized to a 16 x 16 tile.
// The host pads both matrices with zeros, so every tile load is in bounds.
__global__ void tiled_gemm(const double* A, const double* B, double* C, int K, int N) {
    __shared__ double a[TILE][TILE], b[TILE][TILE];
    int x = threadIdx.x, y = threadIdx.y;
    size_t row = blockIdx.y * TILE + y, col = blockIdx.x * TILE + x;
    double sum = 0.0;
    for (int k = 0; k < K; k += TILE) {
        a[y][x] = A[row * K + k + x];
        b[y][x] = B[size_t(k + y) * N + col];
        __syncthreads();
        for (int j = 0; j < TILE; ++j) sum += a[y][j] * b[j][x];
        __syncthreads();
    }
    C[row * N + col] = sum;
}

// Convert directly from FP64 to FP16, rounding to nearest.
void convert_to_half(const double* input, half* output, size_t count) {
    for (size_t i = 0; i < count; ++i) output[i] = __double2half(input[i]);
}

// Each warp in the block owns a different 16 x 16 output tile.
__global__ void wmma_gemm(const half* A, const half* B, float* C, int K, int N) {
    size_t row = blockIdx.y * TILE;
    size_t col = (size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32) * TILE;
    if (col >= size_t(N)) return;  // Warp-uniform, including in the last block.
    wmma::fragment<wmma::matrix_a, TILE, TILE, TILE, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, TILE, TILE, TILE, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, TILE, TILE, TILE, float> sum;
    wmma::fill_fragment(sum, 0.0f);

    for (int k = 0; k < K; k += TILE) {
        // 1. Load a tile from each FP16 matrix into warp fragments.
        wmma::load_matrix_sync(a, A + row * K + k, K);
        wmma::load_matrix_sync(b, B + size_t(k) * N + col, N);
        // 2. Multiply the tiles and accumulate into the FP32 fragment.
        wmma::mma_sync(sum, a, b, sum);
    }
    // 3. Store the finished tile in row-major memory.
    wmma::store_matrix_sync(C + row * N + col, sum, N, wmma::mem_row_major);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

// Managed buffers let the CPU initialize the input and read both GPU results.
template <typename T>
T* allocate(size_t count) {
    if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
        std::fprintf(stderr, "Matrix allocation is too large.\n");
        std::exit(1);
    }
    T* data;
    check(cudaMallocManaged(&data, count * sizeof(T)));
    return data;
}

template <typename Launch>
float time_kernel(Launch launch, int repeats) {
    launch();  // Warm up, including any managed-memory page migration.
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) launch();
    check(cudaGetLastError());
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms, start, stop));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    return ms / repeats;
}

int dimension(const char* text) {
    int n = 0;
    const char* end = text + std::strlen(text);
    auto parsed = std::from_chars(text, end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end || n < 1 || n > INT_MAX - TILE + 1) {
        std::fprintf(stderr, "Invalid matrix dimension: %s\n", text);
        std::exit(2);
    }
    return n;
}

int padded(int n) { return ((n + (TILE - 1)) / TILE) * TILE; }

// Single CPU thread, FP64 i-k-j multiplication, with cache blocking for the large cases.
void cpu_gemm(const double* A, const double* B, double* C, int M, int K, int N, int kp, int np) {
    for (int ii = 0; ii < M; ii += 32)
        for (int kk = 0; kk < K; kk += 64)
            for (int jj = 0; jj < N; jj += 128)
                for (int i = ii; i < std::min(ii + 32, M); ++i) {
                    double* out = C + size_t(i) * N;
                    for (int k = kk; k < std::min(kk + 64, K); ++k) {
                        double a = A[size_t(i) * kp + k];
                        const double* b = B + size_t(k) * np;
                        for (int j = jj; j < std::min(jj + 128, N); ++j) out[j] += a * b[j];
                    }
                }
}

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6 || (argc == 6 && std::strcmp(argv[5], "profile") != 0)) {
        std::fprintf(stderr, "Usage: ./gemm_wmma M K N [threads_per_block] [profile]\n");
        return 2;
    }
    const int M = dimension(argv[1]), K = dimension(argv[2]), N = dimension(argv[3]);
    const int mp = padded(M), kp = padded(K), np = padded(N);
    int threads = argc >= 5 ? dimension(argv[4]) : 32;
    cudaDeviceProp gpu{};
    check(cudaGetDeviceProperties(&gpu, 0));
    if (threads % 32 || threads > gpu.maxThreadsPerBlock) {
        std::fprintf(stderr, "WMMA needs complete warps and a legal block size.\n");
        return 2;
    }
    if (gpu.major < 7 || mp / TILE > gpu.maxGridSize[1] || np / TILE > gpu.maxGridSize[0]) {
        std::fprintf(stderr, "This shape requires a supported launch grid and a WMMA-capable GPU (sm_70+).\n");
        return 2;
    }

    const size_t a_size = size_t(mp) * kp, b_size = size_t(kp) * np, c_size = size_t(mp) * np;
    double* A = allocate<double>(a_size);
    double* B = allocate<double>(b_size);
    half* A16 = allocate<half>(a_size);
    half* B16 = allocate<half>(b_size);
    float* tensor = allocate<float>(c_size);

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> random_value(0.0, 1.0);
    std::fill_n(A, a_size, 0.0);
    std::fill_n(B, b_size, 0.0);
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k) A[size_t(i) * kp + k] = random_value(rng);
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < N; ++j) B[size_t(k) * np + j] = random_value(rng);
    convert_to_half(A, A16, a_size);
    convert_to_half(B, B16, b_size);

    dim3 grid(np / TILE, mp / TILE);
    int warps = threads / 32;
    dim3 warp_grid((np / TILE + warps - 1) / warps, mp / TILE);
    auto launch_wmma = [&] { wmma_gemm<<<warp_grid, threads>>>(A16, B16, tensor, kp, np); };
    if (argc == 6) {
        launch_wmma();  // Nsight skips the warm-up and profiles the second launch.
        check(cudaDeviceSynchronize());
        launch_wmma();
        check(cudaDeviceSynchronize());
        check(cudaFree(A)); check(cudaFree(B)); check(cudaFree(A16)); check(cudaFree(B16)); check(cudaFree(tensor));
        return 0;
    }

    double* naive = allocate<double>(c_size);
    double* tiled = allocate<double>(c_size);
    std::vector<double> reference(size_t(M) * N, 0.0);
    auto start = std::chrono::steady_clock::now();
    cpu_gemm(A, B, reference.data(), M, K, N, kp, np);
    double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    const int repeats = std::max({M, K, N}) <= 2048 ? 5 : 1;
    float gemm_ms = time_kernel([&] { gemm<<<grid, dim3(TILE,TILE)>>>(A, B, naive, kp, np); }, repeats);
    float tiled_ms = time_kernel([&] { tiled_gemm<<<grid, dim3(TILE,TILE)>>>(A, B, tiled, kp, np); }, repeats);
    float wmma_ms = time_kernel(launch_wmma, repeats);
    double tiled_err = 0.0, gemm_err = 0.0, wmma_err = 0.0, max_relative = 0.0;
    bool passed = true;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            size_t pos = size_t(i) * np + j;
            double ref = reference[size_t(i) * N + j];
            double e0 = std::abs(naive[pos] - ref);
            double e1 = std::abs(tiled[pos] - ref), e2 = std::abs(double(tensor[pos]) - ref);
            gemm_err = std::max(gemm_err, e0);
            tiled_err = std::max(tiled_err, e1);
            wmma_err = std::max(wmma_err, e2);
            if (ref != 0) max_relative = std::max(max_relative, e2 / std::abs(ref));
            if (!(e0 <= 1e-12 * (1.0 + ref) && e1 <= 1e-12 * (1.0 + ref) && e2 <= 1e-6 + 0.002 * ref)) passed = false;
        }
    std::printf("M,K,N,threads,repeats,cpu_ms,gemm_ms,tiled_fp64_ms,wmma_ms,gemm_max_abs_error,tiled_max_abs_error,wmma_max_abs_error,wmma_max_rel_pct,check\n");
    std::printf("%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%s\n",
                M, K, N, threads, repeats, cpu_ms, gemm_ms, tiled_ms, wmma_ms, gemm_err, tiled_err,
                wmma_err, 100 * max_relative, passed ? "PASS" : "FAIL");
    check(cudaFree(A));  check(cudaFree(B));
    check(cudaFree(A16)); check(cudaFree(B16));
    check(cudaFree(naive)); check(cudaFree(tiled)); check(cudaFree(tensor));
    return passed ? 0 : 1;
}
