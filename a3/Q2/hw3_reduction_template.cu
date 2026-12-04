// HW3 Question 2: ./hw3_reduction_template N [atomic|shared]
#include <cuda_runtime.h>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

constexpr int BLOCK_SIZE = 256;

// Baseline: each input value updates the global sum.
__global__ void atomic_kernel(const float* input, int n, double* sum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(sum, double(input[i]));
}

// Optimized: reduce 256 values in shared memory, then update the global sum once.
__global__ void reduction_kernel(const float* input, int n, double* sum) {
    __shared__ float partial[BLOCK_SIZE];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    partial[t] = i < n ? input[i] : 0.0f;
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2) {
        if (t < stride) partial[t] += partial[t + stride];
        __syncthreads();
    }
    if (t == 0) atomicAdd(sum, double(partial[0]));
}

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        std::exit(1);
    }
}

using Clock = std::chrono::steady_clock;
using Microseconds = std::chrono::duration<double, std::micro>;

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: ./hw3_reduction_template N [atomic|shared]\n";
        return 1;
    }
    char* end;
    long long length = std::strtoll(argv[1], &end, 10);
    std::string variant = argc == 3 ? argv[2] : "shared";
    if (end == argv[1] || *end != '\0' || length < 0 || length > INT_MAX ||
        (variant != "atomic" && variant != "shared")) {
        std::cerr << "Expected a non-negative int length and atomic or shared.\n";
        return 1;
    }
    int n = static_cast<int>(length);
    std::cout << "n,variant,cpu_sum,gpu_sum,cpu_us,kernel_us,total_us\n" << std::setprecision(16);
    if (n == 0) {
        std::cout << "0," << variant << ",0,0,0,0,0\n";
        return 0;
    }

    std::vector<float> input(n);
    std::mt19937 generator(42);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    for (float& value : input) {
        do { value = uniform(generator); } while (value >= 1.0f);
    }

    float* device_input;
    double* device_sum;
    size_t bytes = input.size() * sizeof(float);
    int blocks = 1 + (n - 1) / BLOCK_SIZE;
    check(cudaMalloc(&device_input, bytes));
    check(cudaMalloc(&device_sum, sizeof(double)));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    for (int run = 0; run <= 5; ++run) {  // One warm-up, then five measurements.
        auto cpu_start = Clock::now();
        double cpu_sum = 0.0;
        for (float value : input) cpu_sum += value;
        double cpu_us = Microseconds(Clock::now() - cpu_start).count();

        auto gpu_start = Clock::now();
        check(cudaMemcpy(device_input, input.data(), bytes, cudaMemcpyHostToDevice));
        check(cudaMemset(device_sum, 0, sizeof(double)));
        check(cudaEventRecord(start));
        if (variant == "atomic")
            atomic_kernel<<<blocks, BLOCK_SIZE>>>(device_input, n, device_sum);
        else
            reduction_kernel<<<blocks, BLOCK_SIZE>>>(device_input, n, device_sum);
        check(cudaGetLastError());
        check(cudaEventRecord(stop));
        double gpu_sum;
        check(cudaMemcpy(&gpu_sum, device_sum, sizeof(double), cudaMemcpyDeviceToHost));
        double total_us = Microseconds(Clock::now() - gpu_start).count();
        float kernel_ms;
        check(cudaEventElapsedTime(&kernel_ms, start, stop));

        if (!std::isfinite(gpu_sum) || std::abs(gpu_sum - cpu_sum) > 1e-12 + 1e-6 * cpu_sum) {
            std::cerr << "Sum mismatch: CPU=" << cpu_sum << ", GPU=" << gpu_sum << '\n';
            return 1;
        }
        if (run > 0)
            std::cout << n << ',' << variant << ',' << cpu_sum << ',' << gpu_sum << ','
                      << cpu_us << ',' << kernel_ms * 1000.0 << ',' << total_us << '\n';
    }

    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(device_input));
    check(cudaFree(device_sum));
    return 0;
}
