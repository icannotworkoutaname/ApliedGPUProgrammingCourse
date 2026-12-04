// Usage: ./gemm_wmma M K N    A is M x K, B is K x N, C is M x N (row-major).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <charconv>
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

// One block is one complete warp (32 threads) and computes one 16 x 16 output tile.
__global__ void wmma_gemm(const half* A, const half* B, float* C, int K, int N) {
    size_t row = blockIdx.y * TILE, col = blockIdx.x * TILE;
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
float time_kernel(Launch launch) {
    launch();  // Warm up, including any managed-memory page migration.
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaEventRecord(start));
    for (int i = 0; i < 10; ++i) launch();
    check(cudaGetLastError());
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms, start, stop));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    return ms / 10;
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

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: ./gemm_wmma M K N\n");
        return 2;
    }
    const int M = dimension(argv[1]), K = dimension(argv[2]), N = dimension(argv[3]);
    const int mp = padded(M), kp = padded(K), np = padded(N);
    cudaDeviceProp gpu{};
    check(cudaGetDeviceProperties(&gpu, 0));
    if (gpu.major < 7 || mp / TILE > gpu.maxGridSize[1] || np / TILE > gpu.maxGridSize[0]) {
        std::fprintf(stderr, "This shape requires a supported launch grid and a WMMA-capable GPU (sm_70+).\n");
        return 2;
    }

    const size_t a_size = size_t(mp) * kp, b_size = size_t(kp) * np, c_size = size_t(mp) * np;
    double* A = allocate<double>(a_size);
    double* B = allocate<double>(b_size);
    half* A16 = allocate<half>(a_size);
    half* B16 = allocate<half>(b_size);
    double* tiled = allocate<double>(c_size);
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
    float tiled_ms = time_kernel([&] { tiled_gemm<<<grid, dim3(TILE, TILE)>>>(A, B, tiled, kp, np); });
    float wmma_ms = time_kernel([&] { wmma_gemm<<<grid, 32>>>(A16, B16, tensor, kp, np); });

    // CPU FP64 reference on the original M x K and K x N matrices.
    std::vector<double> reference(size_t(M) * N, 0.0);
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k) {
            double a = A[size_t(i) * kp + k];
            for (int j = 0; j < N; ++j)
                reference[size_t(i) * N + j] += a * B[size_t(k) * np + j];
        }

    double tiled_err = 0.0, wmma_err = 0.0;
    bool passed = true;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            size_t pos = size_t(i) * np + j;
            double ref = reference[size_t(i) * N + j];
            double e1 = std::abs(tiled[pos] - ref), e2 = std::abs(double(tensor[pos]) - ref);
            tiled_err = std::max(tiled_err, e1);
            wmma_err = std::max(wmma_err, e2);
            if (!(e1 <= 1e-12 * (1.0 + ref) && e2 <= 1e-6 + 0.002 * ref)) passed = false;
        }
    std::printf("M,K,N,tiled_fp64_ms,wmma_ms,tiled_max_abs_error,wmma_max_abs_error,check\n");
    std::printf("%d,%d,%d,%.7g,%.7g,%.8g,%.8g,%s\n", M, K, N, tiled_ms, wmma_ms,
                tiled_err, wmma_err, passed ? "PASS" : "FAIL");
    check(cudaFree(A));  check(cudaFree(B));
    check(cudaFree(A16)); check(cudaFree(B16));
    check(cudaFree(tiled)); check(cudaFree(tensor));
    return passed ? 0 : 1;
}
