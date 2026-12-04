// HW3 Q1: histogram with shared memory and atomics
// Usage: ./histogram <inputLength> [-d uniform|normal] [-v 0..4] [-b blockSize] [-r reps] [-o bins.csv]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <random>
#include <vector>

#define NUM_BINS 4096
#define SATURATION 127u

#define CHECK(call)                                                            \
  do {                                                                         \
    cudaError_t err_ = (call);                                                 \
    if (err_ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_),    \
              __FILE__, __LINE__);                                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

// v0: one global atomicAdd per element
__global__ void histogram_global(unsigned int *input, unsigned int *bins,
                                 unsigned int num_elements,
                                 unsigned int num_bins) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_elements) atomicAdd(&bins[input[i]], 1u);
}

// v1-v3: private histogram per block in shared memory, merged into the global one
template <bool kSkipZero>
__device__ __forceinline__ void histogram_shared_body(const unsigned int *input,
                                                      unsigned int *bins,
                                                      unsigned int num_elements,
                                                      unsigned int num_bins) {
  extern __shared__ unsigned int s_bins[];

  for (unsigned int b = threadIdx.x; b < num_bins; b += blockDim.x) s_bins[b] = 0;
  __syncthreads();

  size_t stride = (size_t)blockDim.x * gridDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < num_elements;
       i += stride)
    atomicAdd(&s_bins[input[i]], 1u);
  __syncthreads();

  for (unsigned int b = threadIdx.x; b < num_bins; b += blockDim.x) {
    unsigned int c = s_bins[b];
    if (!kSkipZero || c != 0) atomicAdd(&bins[b], c);
  }
}

// v1
__global__ void histogram_shared_flush_all(unsigned int *input, unsigned int *bins,
                                           unsigned int num_elements,
                                           unsigned int num_bins) {
  histogram_shared_body<false>(input, bins, num_elements, num_bins);
}

// v2 and v3 (final); they differ only in the grid size
__global__ void histogram_kernel(unsigned int *input, unsigned int *bins,
                                 unsigned int num_elements,
                                 unsigned int num_bins) {

//@@ Insert code below to compute histogram of input using shared memory and atomics
  histogram_shared_body<true>(input, bins, num_elements, num_bins);
}

// v4: as v3, with uint4 loads (cudaMalloc memory is aligned)
__global__ void histogram_vec4(unsigned int *input, unsigned int *bins,
                               unsigned int num_elements,
                               unsigned int num_bins) {
  extern __shared__ unsigned int s_bins[];
  for (unsigned int b = threadIdx.x; b < num_bins; b += blockDim.x) s_bins[b] = 0;
  __syncthreads();

  const uint4 *in4 = reinterpret_cast<const uint4 *>(input);
  size_t n4 = num_elements / 4;
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)blockDim.x * gridDim.x;
  for (size_t i = tid; i < n4; i += stride) {
    uint4 v = in4[i];
    atomicAdd(&s_bins[v.x], 1u);
    atomicAdd(&s_bins[v.y], 1u);
    atomicAdd(&s_bins[v.z], 1u);
    atomicAdd(&s_bins[v.w], 1u);
  }
  // last num_elements % 4 values
  size_t tail = n4 * 4 + tid;
  if (tail < num_elements) atomicAdd(&s_bins[input[tail]], 1u);
  __syncthreads();

  for (unsigned int b = threadIdx.x; b < num_bins; b += blockDim.x) {
    unsigned int c = s_bins[b];
    if (c != 0) atomicAdd(&bins[b], c);
  }
}

__global__ void convert_kernel(unsigned int *bins, unsigned int num_bins) {

//@@ Insert code below to clean up bins that saturate at 127
  unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < num_bins && bins[b] > SATURATION) bins[b] = SATURATION;
}

static double cpu_seconds() {
  struct timeval tp;
  gettimeofday(&tp, NULL);
  return (double)tp.tv_sec + (double)tp.tv_usec * 1.e-6;
}

static void usage(const char *prog) {
  fprintf(stderr,
          "Usage: %s <inputLength> [-d uniform|normal] [-v 0..4] [-b blockSize] "
          "[-r reps] [-o bins.csv]\n",
          prog);
  exit(1);
}

// Global atomics in the merge step of v2-v4: (block, non-empty bin) pairs
static unsigned long long count_flush_atomics(const unsigned int *in, unsigned int n,
                                              int version, unsigned int grid,
                                              unsigned int block) {
  std::vector<unsigned int> stamp(NUM_BINS, 0);  // last block (+1) that touched a bin
  unsigned long long count = 0;
  size_t vec = (version == 4) ? 4 : 1;
  size_t chunk = (size_t)block * vec;            // elements per block per iteration
  size_t body = (version == 4) ? (size_t)(n / 4) * 4 : n;
  size_t nchunks = (body + chunk - 1) / chunk;
  for (unsigned int b = 0; b < grid; ++b) {
    auto touch = [&](size_t i) {
      if (stamp[in[i]] != b + 1) { stamp[in[i]] = b + 1; ++count; }
    };
    for (size_t c = b; c < nchunks; c += grid)
      for (size_t i = c * chunk; i < (c + 1) * chunk && i < body; ++i) touch(i);
    if (b == 0)
      for (size_t i = body; i < n; ++i) touch(i);  // v4 tail
  }
  return count;
}

int main(int argc, char **argv) {

  unsigned int inputLength;
  unsigned int *hostInput;
  unsigned int *hostBins;
  unsigned int *resultRef;
  unsigned int *deviceInput;
  unsigned int *deviceBins;

  //@@ Insert code below to read in inputLength from args
  if (argc < 2) usage(argv[0]);
  inputLength = (unsigned int)strtoul(argv[1], NULL, 10);
  if (inputLength == 0) usage(argv[0]);
  const char *dist = "uniform";
  const char *csvPath = NULL;
  int version = 3;
  int blockSize = 256;
  int reps = 20;
  for (int a = 2; a < argc; ++a) {
    if (a + 1 >= argc) usage(argv[0]);
    if (!strcmp(argv[a], "-d")) dist = argv[++a];
    else if (!strcmp(argv[a], "-v")) version = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-b")) blockSize = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-r")) reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-o")) csvPath = argv[++a];
    else usage(argv[0]);
  }
  bool normal = !strcmp(dist, "normal");
  if ((!normal && strcmp(dist, "uniform")) || version < 0 || version > 4 ||
      blockSize < 32 || blockSize > 1024 || reps < 1)
    usage(argv[0]);

  printf("The input length is %u\n", inputLength);
  printf("Distribution: %s, kernel version: %d\n", dist, version);

  //@@ Insert code below to allocate Host memory for input and output
  hostInput = (unsigned int *)malloc((size_t)inputLength * sizeof(unsigned int));
  hostBins = (unsigned int *)malloc(NUM_BINS * sizeof(unsigned int));
  resultRef = (unsigned int *)malloc(NUM_BINS * sizeof(unsigned int));
  if (!hostInput || !hostBins || !resultRef) {
    fprintf(stderr, "host allocation failed\n");
    return 1;
  }

  //@@ Insert code below to initialize hostInput to random numbers whose values range from 0 to (NUM_BINS - 1)
  std::mt19937 gen(2026);  // fixed seed
  if (normal) {
    std::normal_distribution<double> nd(NUM_BINS / 2.0, NUM_BINS / 8.0);
    for (unsigned int i = 0; i < inputLength; ++i) {
      double x;
      do { x = nd(gen); } while (x < 0.0 || x >= (double)NUM_BINS);
      hostInput[i] = (unsigned int)x;
    }
  } else {
    std::uniform_int_distribution<unsigned int> ud(0, NUM_BINS - 1);
    for (unsigned int i = 0; i < inputLength; ++i) hostInput[i] = ud(gen);
  }

  //@@ Insert code below to create reference result in CPU
  double t0 = cpu_seconds();
  memset(resultRef, 0, NUM_BINS * sizeof(unsigned int));
  for (unsigned int i = 0; i < inputLength; ++i)
    if (resultRef[hostInput[i]] < SATURATION) ++resultRef[hostInput[i]];
  double cpuMs = (cpu_seconds() - t0) * 1e3;

  //@@ Insert code below to allocate GPU memory here
  CHECK(cudaMalloc(&deviceInput, (size_t)inputLength * sizeof(unsigned int)));
  CHECK(cudaMalloc(&deviceBins, NUM_BINS * sizeof(unsigned int)));

  //@@ Insert code to Copy memory to the GPU here
  CHECK(cudaMemcpy(deviceInput, hostInput, (size_t)inputLength * sizeof(unsigned int),
                   cudaMemcpyHostToDevice));

  //@@ Insert code to initialize GPU results
  CHECK(cudaMemset(deviceBins, 0, NUM_BINS * sizeof(unsigned int)));

  //@@ Initialize the grid and block dimensions here
  size_t sharedBytes = (version == 0) ? 0 : NUM_BINS * sizeof(unsigned int);
  unsigned int perThread = (version == 4) ? 4 : 1;
  unsigned long long needed =
      ((unsigned long long)inputLength + (unsigned long long)blockSize * perThread - 1) /
      ((unsigned long long)blockSize * perThread);
  unsigned int gridSize = (unsigned int)needed;
  int numSMs = 0, blocksPerSM = 0;
  CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, 0));
  if (version >= 3) {
    // cap the grid at the number of resident blocks
    void (*k)(unsigned int *, unsigned int *, unsigned int, unsigned int) =
        (version == 4) ? histogram_vec4 : histogram_kernel;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, k, blockSize,
                                                        sharedBytes));
    unsigned int cap = (unsigned int)(numSMs * blocksPerSM);
    if (gridSize > cap) gridSize = cap;
  }
  dim3 block(blockSize), grid(gridSize);

  //@@ Initialize the second grid and block dimensions here
  dim3 block2(256), grid2((NUM_BINS + 255) / 256);

  printf("Histogram kernel: grid %u x block %u, %zu B dynamic shared memory per block\n",
         grid.x, block.x, sharedBytes);
  printf("Convert kernel:   grid %u x block %u\n", grid2.x, block2.x);

  //@@ Launch the GPU Kernel here
  //@@ Launch the second GPU Kernel here
  // one warm-up run, then reps timed runs
  cudaEvent_t e0, e1, e2;
  CHECK(cudaEventCreate(&e0));
  CHECK(cudaEventCreate(&e1));
  CHECK(cudaEventCreate(&e2));
  float histMs = 0.f, convMs = 0.f;
  for (int r = 0; r <= reps; ++r) {
    CHECK(cudaMemset(deviceBins, 0, NUM_BINS * sizeof(unsigned int)));
    CHECK(cudaEventRecord(e0));
    switch (version) {
      case 0: histogram_global<<<grid, block>>>(deviceInput, deviceBins, inputLength, NUM_BINS); break;
      case 1: histogram_shared_flush_all<<<grid, block, sharedBytes>>>(deviceInput, deviceBins, inputLength, NUM_BINS); break;
      case 4: histogram_vec4<<<grid, block, sharedBytes>>>(deviceInput, deviceBins, inputLength, NUM_BINS); break;
      default: histogram_kernel<<<grid, block, sharedBytes>>>(deviceInput, deviceBins, inputLength, NUM_BINS); break;
    }
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(e1));
    convert_kernel<<<grid2, block2>>>(deviceBins, NUM_BINS);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(e2));
    CHECK(cudaEventSynchronize(e2));
    if (r > 0) {
      float a, b;
      CHECK(cudaEventElapsedTime(&a, e0, e1));
      CHECK(cudaEventElapsedTime(&b, e1, e2));
      histMs += a;
      convMs += b;
    }
  }
  histMs /= reps;
  convMs /= reps;

  //@@ Copy the GPU memory back to the CPU here
  CHECK(cudaMemcpy(hostBins, deviceBins, NUM_BINS * sizeof(unsigned int),
                   cudaMemcpyDeviceToHost));

  //@@ Insert code below to compare the output with the reference
  int mismatches = 0;
  unsigned int saturated = 0, nonEmpty = 0;
  for (int b = 0; b < NUM_BINS; ++b) {
    if (hostBins[b] != resultRef[b]) {
      if (mismatches < 5)
        fprintf(stderr, "bin %d: GPU %u, CPU %u\n", b, hostBins[b], resultRef[b]);
      ++mismatches;
    }
    if (resultRef[b] == SATURATION) ++saturated;
    if (resultRef[b] > 0) ++nonEmpty;
  }
  printf("Validation: %s (%d of %d bins differ)\n", mismatches ? "FAIL" : "PASS",
         mismatches, NUM_BINS);
  printf("Bins: %u non-empty, %u saturated at %u\n", nonEmpty, saturated, SATURATION);
  printf("CPU reference time (ms): %.4f\n", cpuMs);
  printf("Kernel time (ms, mean of %d runs): histogram %.4f convert %.4f total %.4f\n",
         reps, histMs, convMs, histMs + convMs);

  // global memory accesses and atomics of one run
  unsigned int convWrites = 0;
  {
    std::vector<unsigned int> raw(NUM_BINS, 0);
    for (unsigned int i = 0; i < inputLength; ++i) ++raw[hostInput[i]];
    for (int b = 0; b < NUM_BINS; ++b) convWrites += raw[b] > SATURATION;
  }
  unsigned long long globalAtomics, sharedAtomics;
  if (version == 0) {
    globalAtomics = inputLength;
    sharedAtomics = 0;
  } else if (version == 1) {
    globalAtomics = (unsigned long long)grid.x * NUM_BINS;
    sharedAtomics = inputLength;
  } else {
    globalAtomics = count_flush_atomics(hostInput, inputLength, version, grid.x, block.x);
    sharedAtomics = inputLength;
  }
  printf("Ops: input_reads %u global_atomics %llu shared_atomics %llu "
         "convert_reads %d convert_writes %u memset_writes %d\n",
         inputLength, globalAtomics, sharedAtomics, NUM_BINS, convWrites, NUM_BINS);

  if (csvPath) {
    FILE *f = fopen(csvPath, "w");
    if (!f) {
      fprintf(stderr, "cannot write %s\n", csvPath);
      return 1;
    }
    fprintf(f, "bin,count\n");
    for (int b = 0; b < NUM_BINS; ++b) fprintf(f, "%d,%u\n", b, hostBins[b]);
    fclose(f);
  }

  //@@ Free the GPU memory here
  CHECK(cudaFree(deviceInput));
  CHECK(cudaFree(deviceBins));
  CHECK(cudaEventDestroy(e0));
  CHECK(cudaEventDestroy(e1));
  CHECK(cudaEventDestroy(e2));

  //@@ Free the CPU memory here
  free(hostInput);
  free(hostBins);
  free(resultRef);

  return mismatches ? 1 : 0;
}
