// HW4 Q2: C = A * B (M x M, float) with CUDA streams.
// Modes: base (1 stream), rows (A split into S-row segments), tiles (T x T tiles of C).
// Usage: matmul_streams M [-m base|rows|tiles] [-s size] [-n nstreams]
//                         [-o depth|breadth] [-r reps] [-c]
// Prints one CSV header and one data row.

#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK_CUDA(call)                                                     \
    do {                                                                     \
        cudaError_t err_ = (call);                                           \
        if (err_ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error '%s' at %s:%d\n",               \
                         cudaGetErrorString(err_), __FILE__, __LINE__);      \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

constexpr int BLOCK_DIM = 16;

// C[rows x cols] = A[rows x K] * B[K x cols], row-major with leading dims.
__global__ void matMulKernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int rows, int cols, int K,
                             size_t lda, size_t ldb, size_t ldc) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows || col >= cols) return;

    float acc = 0.0f;
    const float* aRow = A + row * lda;
    for (int k = 0; k < K; ++k) acc += aRow[k] * B[k * ldb + col];
    C[row * ldc + col] = acc;
}

static void launchMatMul(cudaStream_t s, const float* A, const float* B,
                         float* C, int rows, int cols, int K, size_t ld) {
    const dim3 block(BLOCK_DIM, BLOCK_DIM);
    const dim3 grid((cols + BLOCK_DIM - 1) / BLOCK_DIM,
                    (rows + BLOCK_DIM - 1) / BLOCK_DIM);
    matMulKernel<<<grid, block, 0, s>>>(A, B, C, rows, cols, K, ld, ld, ld);
    CHECK_CUDA(cudaGetLastError());
}

// Inputs are k/16, k in [0, 16]: float sums are exact for M <= 16384,
// so results can be compared bit for bit.
static inline uint64_t mix64(uint64_t i, uint64_t seed) {  // splitmix64
    uint64_t z = i + seed * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline float initValue(uint64_t i, uint64_t seed) {
    return static_cast<float>(mix64(i, seed) % 17) / 16.0f;
}

enum class Mode { Base, Rows, Tiles };
enum class Order { Depth, Breadth };

struct Problem {
    size_t M = 0;
    float *hA = nullptr, *hB = nullptr, *hC = nullptr;  // pinned host
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    std::vector<cudaStream_t> streams;
    size_t bytes() const { return M * M * sizeof(float); }
};

// One block of C: rows [r0, r0+rows), cols [c0, c0+cols).
struct Item {
    int stream;
    int r0, rows, c0, cols;
    int panelA, panelB;  // tiles only
};

static void issueBase(Problem& p) {
    cudaStream_t s = p.streams[0];
    const int M = static_cast<int>(p.M);
    CHECK_CUDA(cudaMemcpyAsync(p.dA, p.hA, p.bytes(), cudaMemcpyHostToDevice, s));
    CHECK_CUDA(cudaMemcpyAsync(p.dB, p.hB, p.bytes(), cudaMemcpyHostToDevice, s));
    launchMatMul(s, p.dA, p.dB, p.dC, M, M, M, p.M);
    CHECK_CUDA(cudaMemcpyAsync(p.hC, p.dC, p.bytes(), cudaMemcpyDeviceToHost, s));
}

// Issue items depth-first or breadth-first (one wave of nstreams items at a time).
template <typename H2D, typename Kern, typename D2H>
static void issueItems(const std::vector<Item>& items, int nstreams,
                       Order order, H2D h2d, Kern kernel, D2H d2h) {
    if (order == Order::Depth) {
        for (const Item& it : items) {
            h2d(it);
            kernel(it);
            d2h(it);
        }
        return;
    }
    for (size_t w = 0; w < items.size(); w += nstreams) {
        const size_t end = std::min(items.size(), w + nstreams);
        for (size_t i = w; i < end; ++i) h2d(items[i]);
        for (size_t i = w; i < end; ++i) kernel(items[i]);
        for (size_t i = w; i < end; ++i) d2h(items[i]);
    }
}

static void issueRows(Problem& p, int S, Order order, cudaEvent_t evB) {
    const int M = static_cast<int>(p.M);
    const int ns = static_cast<int>(p.streams.size());
    const size_t ld = p.M;

    // B first on stream 0; other streams wait for it before their first kernel.
    CHECK_CUDA(cudaMemcpyAsync(p.dB, p.hB, p.bytes(), cudaMemcpyHostToDevice,
                               p.streams[0]));
    CHECK_CUDA(cudaEventRecord(evB, p.streams[0]));
    std::vector<char> waited(ns, 0);
    waited[0] = 1;

    std::vector<Item> items;
    for (int r0 = 0, seg = 0; r0 < M; r0 += S, ++seg)
        items.push_back({seg % ns, r0, std::min(S, M - r0), 0, M, -1, -1});

    issueItems(
        items, ns, order,
        [&](const Item& it) {
            cudaStream_t s = p.streams[it.stream];
            CHECK_CUDA(cudaMemcpyAsync(p.dA + it.r0 * ld, p.hA + it.r0 * ld,
                                       it.rows * ld * sizeof(float),
                                       cudaMemcpyHostToDevice, s));
            if (!waited[it.stream]) {
                CHECK_CUDA(cudaStreamWaitEvent(s, evB, 0));
                waited[it.stream] = 1;
            }
        },
        [&](const Item& it) {
            launchMatMul(p.streams[it.stream], p.dA + it.r0 * ld, p.dB,
                         p.dC + it.r0 * ld, it.rows, M, M, ld);
        },
        [&](const Item& it) {
            CHECK_CUDA(cudaMemcpyAsync(p.hC + it.r0 * ld, p.dC + it.r0 * ld,
                                       it.rows * ld * sizeof(float),
                                       cudaMemcpyDeviceToHost,
                                       p.streams[it.stream]));
        });
}

struct PanelState {
    std::vector<cudaEvent_t> ev;
    std::vector<int> owner;  // stream that copied the panel, -1 = not yet
    std::vector<std::vector<char>> waited;  // [stream][panel]
};

static void issueTiles(Problem& p, int T, Order order, PanelState& pa,
                       PanelState& pb) {
    const int M = static_cast<int>(p.M);
    const int ns = static_cast<int>(p.streams.size());
    const int nt = (M + T - 1) / T;
    const size_t ld = p.M;
    for (PanelState* ps : {&pa, &pb}) {
        std::fill(ps->owner.begin(), ps->owner.end(), -1);
        for (auto& w : ps->waited) std::fill(w.begin(), w.end(), 0);
    }

    std::vector<Item> items;  // row-major tile order
    for (int i = 0; i < nt; ++i)
        for (int j = 0; j < nt; ++j) {
            const int t = i * nt + j;
            items.push_back({t % ns, i * T, std::min(T, M - i * T), j * T,
                             std::min(T, M - j * T), i, j});
        }

    // Copy the panel if nobody has, otherwise wait for whoever did.
    auto need = [&](PanelState& ps, int panel, int sIdx, auto copy) {
        cudaStream_t s = p.streams[sIdx];
        if (ps.owner[panel] < 0) {
            copy(s);
            CHECK_CUDA(cudaEventRecord(ps.ev[panel], s));
            ps.owner[panel] = sIdx;
        } else if (ps.owner[panel] != sIdx && !ps.waited[sIdx][panel]) {
            CHECK_CUDA(cudaStreamWaitEvent(s, ps.ev[panel], 0));
            ps.waited[sIdx][panel] = 1;
        }
    };

    issueItems(
        items, ns, order,
        [&](const Item& it) {
            need(pa, it.panelA, it.stream, [&](cudaStream_t s) {
                CHECK_CUDA(cudaMemcpyAsync(p.dA + it.r0 * ld, p.hA + it.r0 * ld,
                                           it.rows * ld * sizeof(float),
                                           cudaMemcpyHostToDevice, s));
            });
            // B column panel, copied into its place in the full device B.
            need(pb, it.panelB, it.stream, [&](cudaStream_t s) {
                CHECK_CUDA(cudaMemcpy2DAsync(
                    p.dB + it.c0, ld * sizeof(float), p.hB + it.c0,
                    ld * sizeof(float), it.cols * sizeof(float), p.M,
                    cudaMemcpyHostToDevice, s));
            });
        },
        [&](const Item& it) {
            launchMatMul(p.streams[it.stream], p.dA + it.r0 * ld, p.dB + it.c0,
                         p.dC + it.r0 * ld + it.c0, it.rows, it.cols, M, ld);
        },
        [&](const Item& it) {
            CHECK_CUDA(cudaMemcpy2DAsync(
                p.hC + it.r0 * ld + it.c0, ld * sizeof(float),
                p.dC + it.r0 * ld + it.c0, ld * sizeof(float),
                it.cols * sizeof(float), it.rows, cudaMemcpyDeviceToHost,
                p.streams[it.stream]));
        });
}

// Validation: CPU double reference vs the 1-stream result (all elements for
// M <= 1024, sampled rows x cols above), then the streamed result from a
// NaN-filled C vs the 1-stream result, bit for bit.
static double cpuDot(const Problem& p, size_t r, size_t c) {
    double acc = 0.0;
    for (size_t k = 0; k < p.M; ++k)
        acc += static_cast<double>(p.hA[r * p.M + k]) * p.hB[k * p.M + c];
    return acc;
}

static std::vector<size_t> sampleIdx(size_t M, uint64_t seed) {
    if (M <= 1024) {
        std::vector<size_t> all(M);
        for (size_t i = 0; i < M; ++i) all[i] = i;
        return all;
    }
    std::vector<size_t> v = {0, M - 1};
    for (uint64_t i = 0; i < 62; ++i)
        v.push_back(static_cast<size_t>(mix64(i, seed) % M));
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

struct Check {
    bool ok = true;
    size_t cpuChecked = 0, cpuBad = 0, gpuBad = 0;
    std::string how;
};

static double nowMs() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static void usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s M [-m base|rows|tiles] [-s size] [-n nstreams] "
                 "[-o depth|breadth] [-r reps] [-c]\n",
                 argv0);
    std::exit(EXIT_FAILURE);
}

int main(int argc, char** argv) {
    if (argc < 2) usage(argv[0]);
    Problem p;
    p.M = std::strtoull(argv[1], nullptr, 10);
    Mode mode = Mode::Rows;
    Order order = Order::Breadth;
    int S = 256, nstreams = 4, reps = 3;
    bool validate = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) usage(argv[0]);
            return argv[++i];
        };
        if (a == "-m") {
            const std::string m = next();
            if (m == "base") mode = Mode::Base;
            else if (m == "rows") mode = Mode::Rows;
            else if (m == "tiles") mode = Mode::Tiles;
            else usage(argv[0]);
        } else if (a == "-s") S = std::atoi(next().c_str());
        else if (a == "-n") nstreams = std::atoi(next().c_str());
        else if (a == "-r") reps = std::atoi(next().c_str());
        else if (a == "-o") {
            const std::string o = next();
            if (o == "depth") order = Order::Depth;
            else if (o == "breadth") order = Order::Breadth;
            else usage(argv[0]);
        } else if (a == "-c") validate = true;
        else usage(argv[0]);
    }
    if (p.M == 0 || p.M > 16384 || S <= 0 || nstreams <= 0 || reps <= 0)
        usage(argv[0]);
    if (mode == Mode::Base) { S = 0; nstreams = 1; }
    const char* modeName = mode == Mode::Base ? "base" : mode == Mode::Rows ? "rows" : "tiles";
    const char* orderName = order == Order::Depth ? "depth" : "breadth";

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::fprintf(stderr,
                 "device %s, %d SMs, copy engines %d, concurrent kernels %d\n",
                 prop.name, prop.multiProcessorCount, prop.asyncEngineCount,
                 prop.concurrentKernels);

    // (1) allocate and initialise (not timed)
    const size_t n = p.M * p.M;
    CHECK_CUDA(cudaMallocHost(&p.hA, p.bytes()));
    CHECK_CUDA(cudaMallocHost(&p.hB, p.bytes()));
    CHECK_CUDA(cudaMallocHost(&p.hC, p.bytes()));
    CHECK_CUDA(cudaMalloc(&p.dA, p.bytes()));
    CHECK_CUDA(cudaMalloc(&p.dB, p.bytes()));
    CHECK_CUDA(cudaMalloc(&p.dC, p.bytes()));
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
        p.hA[i] = initValue(i, 1);
        p.hB[i] = initValue(i, 2);
    }
    p.streams.resize(nstreams);
    for (auto& s : p.streams)
        CHECK_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    cudaEvent_t evB;
    CHECK_CUDA(cudaEventCreateWithFlags(&evB, cudaEventDisableTiming));
    PanelState pa, pb;
    if (mode == Mode::Tiles) {
        const int nt = static_cast<int>((p.M + S - 1) / S);
        for (PanelState* ps : {&pa, &pb}) {
            ps->ev.resize(nt);
            for (auto& e : ps->ev)
                CHECK_CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            ps->owner.assign(nt, -1);
            ps->waited.assign(nstreams, std::vector<char>(nt, 0));
        }
    }

    auto runOnce = [&](Mode m) {
        if (m == Mode::Base) issueBase(p);
        else if (m == Mode::Rows) issueRows(p, S, order, evB);
        else issueTiles(p, S, order, pa, pb);
    };

    // Warm-up: a full run for small M, a tiny launch and copy per stream above.
    if (p.M <= 4096) {
        runOnce(mode);
    } else {
        for (auto s : p.streams) {
            matMulKernel<<<1, dim3(BLOCK_DIM, BLOCK_DIM), 0, s>>>(
                p.dA, p.dB, p.dC, 1, 1, 1, 1, 1, 1);
            CHECK_CUDA(cudaMemcpyAsync(p.dA, p.hA, 4096, cudaMemcpyHostToDevice, s));
            CHECK_CUDA(cudaMemcpyAsync(p.hC, p.dC, 4096, cudaMemcpyDeviceToHost, s));
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // (2)(3)(4) timed end to end.
    std::vector<double> times;
    for (int r = 0; r < reps; ++r) {
        CHECK_CUDA(cudaDeviceSynchronize());
        nvtxRangePushA("timed run");
        const double t0 = nowMs();
        runOnce(mode);
        CHECK_CUDA(cudaDeviceSynchronize());
        times.push_back(nowMs() - t0);
        nvtxRangePop();
    }
    std::vector<double> sorted = times;
    std::sort(sorted.begin(), sorted.end());
    const double median = sorted[sorted.size() / 2];

    Check chk;
    if (validate) {
        std::vector<float> ref(n);  // 1-stream result
        CHECK_CUDA(cudaMemset(p.dC, 0xFF, p.bytes()));
        issueBase(p);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::memcpy(ref.data(), p.hC, p.bytes());

        const auto rows = sampleIdx(p.M, 3);
        const auto cols = sampleIdx(p.M, 4);
        size_t bad = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : bad)
        for (long long ri = 0; ri < static_cast<long long>(rows.size()); ++ri)
            for (size_t c : cols)
                if (static_cast<double>(ref[rows[ri] * p.M + c]) != cpuDot(p, rows[ri], c))
                    ++bad;
        chk.cpuChecked = rows.size() * cols.size();
        chk.cpuBad = bad;

        if (mode != Mode::Base) {
            std::memset(p.hC, 0xFF, p.bytes());
            CHECK_CUDA(cudaMemset(p.dC, 0xFF, p.bytes()));
            runOnce(mode);
            CHECK_CUDA(cudaDeviceSynchronize());
            size_t gbad = 0;
#pragma omp parallel for schedule(static) reduction(+ : gbad)
            for (long long i = 0; i < static_cast<long long>(n); ++i)
                if (std::memcmp(&p.hC[i], &ref[i], sizeof(float)) != 0) ++gbad;
            chk.gpuBad = gbad;
        }
        chk.ok = chk.cpuBad == 0 && chk.gpuBad == 0;
        chk.how = std::string(p.M <= 1024 ? "cpu_full:" : "cpu_sampled:") +
                  std::to_string(chk.cpuChecked) + "/bad:" +
                  std::to_string(chk.cpuBad) +
                  (mode == Mode::Base ? "" : "|vs_1stream_all:" +
                       std::to_string(n) + "/bad:" + std::to_string(chk.gpuBad)) +
                  (chk.ok ? "|PASS" : "|FAIL");
    }

    const double gflops = 2.0 * p.M * p.M * p.M / (median * 1e6);
    std::printf("mode,M,size,streams,order,reps,median_ms,min_ms,max_ms,gflops,validation\n");
    std::printf("%s,%zu,%d,%d,%s,%d,%.3f,%.3f,%.3f,%.1f,%s\n", modeName, p.M, S,
                nstreams, orderName, reps, median, sorted.front(),
                sorted.back(), gflops, validate ? chk.how.c_str() : "off");

    for (PanelState* ps : {&pa, &pb})
        for (auto e : ps->ev) CHECK_CUDA(cudaEventDestroy(e));
    CHECK_CUDA(cudaEventDestroy(evB));
    for (auto s : p.streams) CHECK_CUDA(cudaStreamDestroy(s));
    CHECK_CUDA(cudaFree(p.dA));
    CHECK_CUDA(cudaFree(p.dB));
    CHECK_CUDA(cudaFree(p.dC));
    CHECK_CUDA(cudaFreeHost(p.hA));
    CHECK_CUDA(cudaFreeHost(p.hB));
    CHECK_CUDA(cudaFreeHost(p.hC));
    if (validate && !chk.ok) {
        std::fprintf(stderr, "validation FAILED: %s\n", chk.how.c_str());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
