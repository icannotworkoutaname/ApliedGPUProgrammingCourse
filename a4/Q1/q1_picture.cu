#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void PictureKernel(const float* input, float* output, int width, int height,
                              int* valid) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    bool inside = row < height && col < width;

    // Record 1 for a real pixel and 0 for a thread outside the image.
    int gridWidth = gridDim.x * blockDim.x;
    valid[row * gridWidth + col] = inside;

    if (inside) {
        int pixel = row * width + col;
        output[pixel] = 2.0f * input[pixel];
    }
}

void run(int width, int height) {
    // Round up so that the last block covers the edge of the image.
    dim3 block(64, 16);
    dim3 grid((width + 63) / 64, (height + 15) / 16);
    int threads = grid.x * grid.y * 64 * 16;
    int warps = threads / 32;
    int pixels = width * height;

    // Managed memory lets the CPU and GPU use the same arrays.
    float *input, *output;
    int* valid;
    check(cudaMallocManaged(&input, pixels * sizeof(float)));
    check(cudaMallocManaged(&output, pixels * sizeof(float)));
    check(cudaMallocManaged(&valid, threads * sizeof(int)));
    for (int i = 0; i < pixels; ++i) {
        input[i] = float(i + 1);
        output[i] = 0.0f;
    }

    PictureKernel<<<grid, block>>>(input, output, width, height, valid);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    // Each block row is 64 threads wide, so each group of 32 is one warp.
    int full = 0, divergent = 0, empty = 0, validPixels = 0;
    for (int start = 0; start < threads; start += 32) {
        int count = 0;
        for (int i = 0; i < 32; ++i) {
            count += valid[start + i];
        }
        validPixels += count;
        if (count == 32) {
            ++full;
        } else if (count == 0) {
            ++empty;
        } else {
            ++divergent;
        }
    }

    // Check every output pixel on the CPU.
    int errors = 0;
    for (int i = 0; i < pixels; ++i)
        if (output[i] != 2.0f * input[i]) ++errors;

    std::printf("%d,%d,%d,%d,%d,%d,%d,%d\n",
                width, height, warps, full, divergent, empty, validPixels, errors);
    check(cudaFree(input));
    check(cudaFree(output));
    check(cudaFree(valid));
}

int main() {
    std::puts("X,Y,warps,full,divergent,empty,valid_pixels,pixel_errors");
    run(800, 600);
    run(600, 800);
    run(600, 899);
}
