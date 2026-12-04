// You are free to modify this file
// but do not change the function signatures of bfsLevelKernel or bfsGPU.

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <string>
#include "graph.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_),        \
                   __FILE__, __LINE__);                                         \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// One level of a level-synchronous BFS.
//
// One thread per vertex v. If v is on the current frontier, visit every neighbor u of v:
//     neighbors of v are colIdx[rowPtr[v]] ... colIdx[rowPtr[v+1] - 1]
// If u is unvisited (level[u] == -1), set level[u] = curLevel + 1 so that u will be on the next frontier
// If any vertex was newly visited, set *changed = 1 so that the host knows to continue to the next level.
//
// No atomic operations are needed. Within one launch, every thread that discovers
// the same u writes the identical value curLevel + 1. Aligned 4-byte global stores
// are not torn, so these racing stores are benign; the shared changed flag only
// transitions from 0 to 1, and every thread writes that same value.
// ---------------------------------------------------------------------------
__global__ void bfsLevelKernel(const int* rowPtr, const int* colIdx, int* level,
                               int V, int curLevel, int* changed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    if (level[v] != curLevel) return;

    for (int i = rowPtr[v]; i < rowPtr[v + 1]; ++i) {
        int u = colIdx[i];
        if (level[u] == -1) {
            level[u] = curLevel + 1;
            *changed = 1;
        }
    }
}

float bfsGPU(const CSRGraph& g, int src, std::vector<int>& level, int& numLevels) {
    int *dRowPtr, *dColIdx, *dLevel, *dChanged;
    CUDA_CHECK(cudaMalloc(&dRowPtr, (g.V + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dColIdx, g.E * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dLevel, g.V * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dChanged, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dRowPtr, g.rowPtr.data(), (g.V + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dColIdx, g.colIdx.data(), g.E * sizeof(int), cudaMemcpyHostToDevice));

    // All vertices unvisited (-1), except the source (level 0).
    level.assign(g.V, -1);
    level[src] = 0;
    CUDA_CHECK(cudaMemcpy(dLevel, level.data(), g.V * sizeof(int), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    int curLevel = 0;
    numLevels = 0;
    int blocks = (g.V + 255) / 256;
    int changed = 0;
    do {
        CUDA_CHECK(cudaMemset(dChanged, 0, sizeof(int)));
        bfsLevelKernel<<<blocks, 256>>>(dRowPtr, dColIdx, dLevel, g.V, curLevel, dChanged);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&changed, dChanged, sizeof(int), cudaMemcpyDeviceToHost));
        ++curLevel;
        numLevels = curLevel;
    } while (changed != 0);

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaMemcpy(level.data(), dLevel, g.V * sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(dRowPtr);
    cudaFree(dColIdx);
    cudaFree(dLevel);
    cudaFree(dChanged);
    return elapsedMs;
}

static void printFrontiers(const std::vector<int>& refLevel) {
    int maxLevel = -1;
    for (int l : refLevel) maxLevel = std::max(maxLevel, l);
    std::vector<int> frontier(maxLevel + 1, 0);
    for (int l : refLevel) {
        if (l >= 0) ++frontier[l];
    }
    int maxFrontier = 0;
    int maxFrontierLaunch = 0;
    for (int l = 0; l <= maxLevel; ++l) {
        printf("LEVEL %d launch %d frontier %d\n", l, l + 1, frontier[l]);
        if (frontier[l] > maxFrontier) {
            maxFrontier = frontier[l];
            maxFrontierLaunch = l + 1;
        }
    }
    printf("MAXFRONTIER launch %d level %d frontier %d\n",
           maxFrontierLaunch, maxFrontierLaunch - 1, maxFrontier);
}

int main(int argc, char** argv) {
    const char* input = argc > 1 ? argv[1] : "grid";
    int runs = 1;
    bool verbose = false;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-v") {
            verbose = true;
        } else {
            char* end = nullptr;
            long value = std::strtol(arg.c_str(), &end, 10);
            if (end == arg.c_str() || *end != '\0' || value < 1 || value > 1000000) {
                printf("invalid runs '%s' (expected a positive integer)\n", arg.c_str());
                return 1;
            }
            runs = static_cast<int>(value);
        }
    }

    CSRGraph g = loadInput(input);
    if (g.V == 0) return 1;
    const int src = 0;
    printf("Input %s: %d vertices, %lld directed edges (avg degree %.1f, max degree %d)\n",
           input, g.V, g.E, (double)g.E / g.V,
           [&] { int m = 0; for (int v = 0; v < g.V; ++v) m = std::max(m, g.rowPtr[v + 1] - g.rowPtr[v]); return m; }());

    std::vector<int> refLevel, gpuLevel;
    std::vector<double> cpuTimes;
    std::vector<float> gpuTimes;
    double cpuMs = 0.0;
    float gpuMs = 0.0f;
    int cpuLevels = 0;
    int gpuLevels = 0;
    bool ok = true;
    for (int run = 0; run < runs; ++run) {
        double c0 = nowMs();
        cpuLevels = bfsCPU(g, src, refLevel);
        double cpuTime = nowMs() - c0;
        cpuTimes.push_back(cpuTime);

        gpuMs = bfsGPU(g, src, gpuLevel, gpuLevels);
        gpuTimes.push_back(gpuMs);
        if (!verify(refLevel, gpuLevel)) ok = false;
    }

    const std::vector<double> cpuRuns = cpuTimes;  // run order, kept for printing
    const std::vector<float> gpuRuns = gpuTimes;
    std::sort(cpuTimes.begin(), cpuTimes.end());
    std::sort(gpuTimes.begin(), gpuTimes.end());
    int middle = runs / 2;
    cpuMs = (runs % 2 != 0) ? cpuTimes[middle]
                            : (cpuTimes[middle - 1] + cpuTimes[middle]) * 0.5;
    gpuMs = (runs % 2 != 0) ? gpuTimes[middle]
                            : (gpuTimes[middle - 1] + gpuTimes[middle]) * 0.5f;
    long long reached = 0;
    for (int l : refLevel) reached += (l >= 0);
    printf("CPU BFS: %8.2f ms, %d levels, %lld vertices reached\n", cpuMs, cpuLevels, reached);
    printf("GPU BFS: %8.2f ms, %d levels\n", gpuMs, gpuLevels);
    printf("Result: %s", ok ? "PASS" : "FAIL");
    if (ok) printf("   speedup %.2fx, GPU %.1f MTEPS", cpuMs / gpuMs, g.E / (gpuMs * 1e3));
    printf("\n");

    if (runs > 1) {
        printf("(median over %d runs: CPU = %.2f ms, GPU = %.2f ms)\n", runs, cpuMs, gpuMs);
        printf("CPU times:");
        for (double t : cpuTimes) printf(" %.2f", t);
        printf("\nGPU times:");
        for (float t : gpuTimes) printf(" %.2f", t);
        printf("\n");
    }
    if (verbose) printFrontiers(refLevel);

    return ok ? 0 : 1;
}
