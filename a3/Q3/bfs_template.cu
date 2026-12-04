// You are free to modify this file
// but do not change the function signatures of bfsLevelKernel or bfsGPU.

#include <cstdio>
#include <cstdlib>
#include <vector>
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
// TODO (1): one level of a level-synchronous BFS.
//
//   One thread per vertex v. If v is on the current frontier, visit every neighbor u of v:
//       neighbors of v are colIdx[rowPtr[v]] ... colIdx[rowPtr[v+1] - 1]
//   If u is unvisited (level[u] == -1), set level[u] = curLevel + 1 so that u will be on the next frontier
//  If any vertex was newly visited, set *changed = 1 so that the host (in TODO(2)) knows to continue to the next level.
// ---------------------------------------------------------------------------
__global__ void bfsLevelKernel(const int* rowPtr, const int* colIdx, int* level,
                               int V, int curLevel, int* changed) {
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

    // -----------------------------------------------------------------------
    // TODO (2): the level loop on the host.
    //   curLevel = 0
    //   repeat:
    //     set *dChanged = 0                      (cudaMemset or cudaMemcpy)
    //     launch bfsLevelKernel with enough blocks of 256 threads to cover V
    //     copy dChanged back to the host
    //     curLevel++
    //   until nothing changed
    //   numLevels = number of levels that contain at least one vertex
    // -----------------------------------------------------------------------

    // -----------------------------------------------------------------------
    // TODO (3):
    // copy dLevel back into level.
    // print the timing information and return the elapsed time
    // -----------------------------------------------------------------------

    cudaFree(dRowPtr);
    cudaFree(dColIdx);
    cudaFree(dLevel);
    cudaFree(dChanged);
    return 0.0f;
}

int main(int argc, char** argv) {
    const char* input = argc > 1 ? argv[1] : "grid";
    CSRGraph g = loadInput(input);
    if (g.V == 0) return 1;
    const int src = 0;
    printf("Input %s: %d vertices, %lld directed edges (avg degree %.1f, max degree %d)\n",
           input, g.V, g.E, (double)g.E / g.V,
           [&] { int m = 0; for (int v = 0; v < g.V; ++v) m = std::max(m, g.rowPtr[v + 1] - g.rowPtr[v]); return m; }());

    std::vector<int> refLevel, gpuLevel;
    double c0 = nowMs();
    int cpuLevels = bfsCPU(g, src, refLevel);
    double cpuMs = nowMs() - c0;
    long long reached = 0;
    for (int l : refLevel) reached += (l >= 0);
    printf("CPU BFS: %8.2f ms, %d levels, %lld vertices reached\n", cpuMs, cpuLevels, reached);

    int gpuLevels = 0;
    float gpuMs = bfsGPU(g, src, gpuLevel, gpuLevels);
    printf("GPU BFS: %8.2f ms, %d levels\n", gpuMs, gpuLevels);

    bool ok = verify(refLevel, gpuLevel);
    printf("Result: %s", ok ? "PASS" : "FAIL");
    if (ok) printf("   speedup %.2fx, GPU %.1f MTEPS", cpuMs / gpuMs, g.E / (gpuMs * 1e3));
    printf("\n");
    return ok ? 0 : 1;
}
