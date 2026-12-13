/*
Unit test and benchmark of the Task 1 kernels against the baseline kernels.
Usage: ./bench_task1 [N]   (N = B*T rows, default 4096)
err32: Task 1 vs baseline; err16: Task 1 __half vs Task 1 float.
*/
#define TESTING
#include "../../train_gpt2_fp32.cu"
#include "../../llmc/task1_kernels.cuh"

#include <algorithm>
#include <random>
#include <vector>

// ---------------------------------------------------------------------------- utils

static std::mt19937 rng(1337);

std::vector<float> randv(size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) { x = u(rng); }
    return v;
}

template<class T>
T* to_dev(const std::vector<float>& h) {
    std::vector<T> tmp(h.size());
    for (size_t i = 0; i < h.size(); i++) { tmp[i] = (T)h[i]; }
    T* d;
    cudaCheck(cudaMalloc(&d, h.size() * sizeof(T)));
    cudaCheck(cudaMemcpy(d, tmp.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template<class T>
std::vector<float> to_host(const T* d, size_t n) {
    std::vector<T> tmp(n);
    cudaCheck(cudaMemcpy(tmp.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    std::vector<float> h(n);
    for (size_t i = 0; i < n; i++) { h[i] = (float)tmp[i]; }
    return h;
}

// round through fp16 so both paths get the same inputs
std::vector<float> round_half(std::vector<float> v) {
    for (auto& x : v) { x = __half2float(__float2half(x)); }
    return v;
}

// max |a - b| / max |b|
double nerr(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 1e-30;
    for (size_t i = 0; i < a.size(); i++) {
        num = std::max(num, (double)std::fabs(a[i] - b[i]));
        den = std::max(den, (double)std::fabs(b[i]));
    }
    return num / den;
}

template<class F>
float median_ms(F f, int reps = 50) {
    cudaEvent_t a, b;
    cudaCheck(cudaEventCreate(&a));
    cudaCheck(cudaEventCreate(&b));
    for (int i = 0; i < 5; i++) { f(); } // warm-up
    std::vector<float> t(reps);
    for (int i = 0; i < reps; i++) {
        cudaCheck(cudaEventRecord(a));
        f();
        cudaCheck(cudaEventRecord(b));
        cudaCheck(cudaEventSynchronize(b));
        cudaCheck(cudaEventElapsedTime(&t[i], a, b));
    }
    std::sort(t.begin(), t.end());
    cudaCheck(cudaEventDestroy(a));
    cudaCheck(cudaEventDestroy(b));
    return t[reps / 2];
}

static int failures = 0;

void report(const char* name, float base_ms, float new_ms, double bytes, double err32, double err16) {
    const bool ok = err32 < 1e-4 && err16 < 2e-2;
    if (!ok) { failures++; }
    printf("%-34s %9.1f %9.1f %7.2fx %8.1f   %.1e   %.1e   %s\n", name, base_ms * 1e3, new_ms * 1e3,
           base_ms / new_ms, bytes / (new_ms * 1e-3) / 1e9, err32, err16, ok ? "PASS" : "FAIL");
}

// ---------------------------------------------------------------------------- K1

void test_residual_layernorm(int N, int C) {
    auto a = round_half(randv((size_t)N * C));
    auto b = round_half(randv((size_t)N * C));
    auto w = round_half(randv(C, 0.5f, 1.5f));
    auto bi = round_half(randv(C, -0.2f, 0.2f));
    size_t NC = (size_t)N * C;

    float *da = to_dev<float>(a), *db = to_dev<float>(b), *dw = to_dev<float>(w), *dbi = to_dev<float>(bi);
    float *res0, *out0, *mean0, *rstd0, *res1, *out1, *mean1, *rstd1;
    cudaCheck(cudaMalloc(&res0, NC * 4)); cudaCheck(cudaMalloc(&out0, NC * 4));
    cudaCheck(cudaMalloc(&res1, NC * 4)); cudaCheck(cudaMalloc(&out1, NC * 4));
    cudaCheck(cudaMalloc(&mean0, N * 4)); cudaCheck(cudaMalloc(&rstd0, N * 4));
    cudaCheck(cudaMalloc(&mean1, N * 4)); cudaCheck(cudaMalloc(&rstd1, N * 4));

    auto base = [&]() {
        residual_forward_kernel<<<CEIL_DIV(NC, 256), 256>>>(res0, da, db, (int)NC);
        layernorm_forward_kernel3<<<CEIL_DIV(N * 32, 512), 512>>>(out0, mean0, rstd0, res0, dw, dbi, N, C);
    };
    auto fused = [&]() { task1::residual_layernorm_forward<float>(res1, out1, mean1, rstd1, da, db, dw, dbi, N, C); };
    base(); fused();
    cudaCheck(cudaDeviceSynchronize());
    double e32 = std::max({nerr(to_host(res1, NC), to_host(res0, NC)), nerr(to_host(out1, NC), to_host(out0, NC)),
                           nerr(to_host(mean1, N), to_host(mean0, N)), nerr(to_host(rstd1, N), to_host(rstd0, N))});

    __half *ha = to_dev<__half>(a), *hb = to_dev<__half>(b), *hw = to_dev<__half>(w), *hbi = to_dev<__half>(bi);
    __half *hres, *hout;
    float *hmean, *hrstd;
    cudaCheck(cudaMalloc(&hres, NC * 2)); cudaCheck(cudaMalloc(&hout, NC * 2));
    cudaCheck(cudaMalloc(&hmean, N * 4)); cudaCheck(cudaMalloc(&hrstd, N * 4));
    task1::residual_layernorm_forward<__half>(hres, hout, hmean, hrstd, ha, hb, hw, hbi, N, C);
    cudaCheck(cudaDeviceSynchronize());
    double e16 = std::max(nerr(to_host(hout, NC), to_host(out1, NC)), nerr(to_host(hres, NC), to_host(res1, NC)));

    float tb = median_ms(base), tn = median_ms(fused);
    report("K1 residual+layernorm fwd", tb, tn, 4.0 * NC * 4, e32, e16);
    float th = median_ms([&]() { task1::residual_layernorm_forward<__half>(hres, hout, hmean, hrstd, ha, hb, hw, hbi, N, C); });
    printf("%-34s %9s %9.1f %8s %8.1f\n", "   (same, fp16 storage)", "", th * 1e3, "", 4.0 * NC * 2 / (th * 1e-3) / 1e9);

    // plain layernorm
    auto ln_base = [&]() { layernorm_forward_kernel3<<<CEIL_DIV(N * 32, 512), 512>>>(out0, mean0, rstd0, da, dw, dbi, N, C); };
    auto ln_new = [&]() { task1::residual_layernorm_forward<float>(nullptr, out1, mean1, rstd1, da, nullptr, dw, dbi, N, C); };
    ln_base(); ln_new();
    cudaCheck(cudaDeviceSynchronize());
    double e32ln = std::max(nerr(to_host(out1, NC), to_host(out0, NC)), nerr(to_host(rstd1, N), to_host(rstd0, N)));
    report("K1 layernorm fwd (no residual)", median_ms(ln_base), median_ms(ln_new), 2.0 * NC * 4, e32ln, 0.0);

    for (void* p : std::vector<void*>{da, db, dw, dbi, res0, out0, mean0, rstd0, res1, out1, mean1, rstd1,
                                      ha, hb, hw, hbi, hres, hout, hmean, hrstd}) { cudaCheck(cudaFree(p)); }
}

// ---------------------------------------------------------------------------- K2

void test_gelu_bias(int N, int OC) {
    size_t NO = (size_t)N * OC;
    auto d = round_half(randv(NO, -0.01f, 0.01f));
    auto x = round_half(randv(NO, -3.0f, 3.0f));

    float *dd0 = to_dev<float>(d), *dd1 = to_dev<float>(d), *dx = to_dev<float>(x);
    float *bias0, *bias1;
    cudaCheck(cudaMalloc(&bias0, OC * 4)); cudaCheck(cudaMalloc(&bias1, OC * 4));
    cudaCheck(cudaMemset(bias0, 0, OC * 4)); cudaCheck(cudaMemset(bias1, 0, OC * 4));

    auto base = [&]() {
        gelu_backward_kernel<<<CEIL_DIV(NO, 128), 128>>>(dd0, dx, dd0, (int)NO);
        matmul_backward_bias_kernel4<<<OC / 32, 1024, 1024 * sizeof(float)>>>(bias0, dd0, 1, N, OC);
    };
    auto fused = [&]() { task1::gelu_backward_bias<float>(dd1, dx, bias1, N, OC); };
    base(); fused();
    cudaCheck(cudaDeviceSynchronize());
    auto ref_d = to_host(dd1, NO), ref_b = to_host(bias1, OC);
    double e32 = std::max(nerr(ref_d, to_host(dd0, NO)), nerr(ref_b, to_host(bias0, OC)));

    __half *hd = to_dev<__half>(d), *hx = to_dev<__half>(x);
    float* hbias;
    cudaCheck(cudaMalloc(&hbias, OC * 4)); cudaCheck(cudaMemset(hbias, 0, OC * 4));
    task1::gelu_backward_bias<__half>(hd, hx, hbias, N, OC);
    cudaCheck(cudaDeviceSynchronize());
    double e16 = std::max(nerr(to_host(hd, NO), ref_d), nerr(to_host(hbias, OC), ref_b));

    char name[64];
    snprintf(name, sizeof(name), "K2 gelu bwd + dbias (OC=%d)", OC);
    report(name, median_ms(base), median_ms(fused), 3.0 * NO * 4, e32, e16);
    float th = median_ms([&]() { task1::gelu_backward_bias<__half>(hd, hx, hbias, N, OC); });
    printf("%-34s %9s %9.1f %8s %8.1f\n", "   (same, fp16 storage)", "", th * 1e3, "", 3.0 * NO * 2 / (th * 1e-3) / 1e9);

    for (void* p : std::vector<void*>{dd0, dd1, dx, bias0, bias1, hd, hx, hbias}) { cudaCheck(cudaFree(p)); }
}

void test_bias(int N, int OC) {
    size_t NO = (size_t)N * OC;
    auto d = round_half(randv(NO, -0.01f, 0.01f));
    float* dd = to_dev<float>(d);
    float *bias0, *bias1;
    cudaCheck(cudaMalloc(&bias0, OC * 4)); cudaCheck(cudaMalloc(&bias1, OC * 4));
    cudaCheck(cudaMemset(bias0, 0, OC * 4)); cudaCheck(cudaMemset(bias1, 0, OC * 4));
    auto base = [&]() { matmul_backward_bias_kernel4<<<OC / 32, 1024, 1024 * sizeof(float)>>>(bias0, dd, 1, N, OC); };
    auto fast = [&]() { task1::bias_backward<float>(bias1, dd, N, OC); };
    base(); fast();
    cudaCheck(cudaDeviceSynchronize());
    auto ref_b = to_host(bias1, OC);
    double e32 = nerr(ref_b, to_host(bias0, OC));

    __half* hd = to_dev<__half>(d);
    float* hbias;
    cudaCheck(cudaMalloc(&hbias, OC * 4)); cudaCheck(cudaMemset(hbias, 0, OC * 4));
    task1::bias_backward<__half>(hbias, hd, N, OC);
    cudaCheck(cudaDeviceSynchronize());
    double e16 = nerr(to_host(hbias, OC), ref_b);

    char name[64];
    snprintf(name, sizeof(name), "K2 dbias (OC=%d)", OC);
    report(name, median_ms(base), median_ms(fast), 1.0 * NO * 4, e32, e16);
    for (void* p : std::vector<void*>{dd, bias0, bias1, hd, hbias}) { cudaCheck(cudaFree(p)); }
}

// ---------------------------------------------------------------------------- K3

void test_layernorm_backward(int N, int C) {
    size_t NC = (size_t)N * C;
    auto inp = round_half(randv(NC));
    auto dout = round_half(randv(NC, -0.01f, 0.01f));
    auto dinp = round_half(randv(NC, -0.01f, 0.01f));
    auto w = round_half(randv(C, 0.5f, 1.5f));
    auto bi = round_half(randv(C, -0.2f, 0.2f));

    float *ddout = to_dev<float>(dout), *dw = to_dev<float>(w), *dbi = to_dev<float>(bi);
    float *dmean, *drstd, *scratch_out;
    cudaCheck(cudaMalloc(&dmean, N * 4)); cudaCheck(cudaMalloc(&drstd, N * 4));
    cudaCheck(cudaMalloc(&scratch_out, NC * 4));
    float* dinput = to_dev<float>(inp);
    task1::residual_layernorm_forward<float>(nullptr, scratch_out, dmean, drstd, dinput, nullptr, dw, dbi, N, C);

    float *dinp0 = to_dev<float>(dinp), *dinp1 = to_dev<float>(dinp);
    float *gw0, *gb0, *gw1, *gb1;
    for (float** p : {&gw0, &gb0, &gw1, &gb1}) { cudaCheck(cudaMalloc(p, C * 4)); cudaCheck(cudaMemset(*p, 0, C * 4)); }

    auto base = [&]() {
        layernorm_backward_kernel2<<<CEIL_DIV(32 * N, 512), 512, 2 * C * sizeof(float)>>>(
            dinp0, gw0, gb0, ddout, dinput, dw, dmean, drstd, 1, N, C);
    };
    auto fast = [&]() { task1::layernorm_backward<float>(dinp1, gw1, gb1, ddout, dinput, dw, dmean, drstd, N, C); };
    base(); fast();
    cudaCheck(cudaDeviceSynchronize());
    auto ref_dinp = to_host(dinp1, NC), ref_gw = to_host(gw1, C), ref_gb = to_host(gb1, C);
    double e32 = std::max({nerr(ref_dinp, to_host(dinp0, NC)), nerr(ref_gw, to_host(gw0, C)), nerr(ref_gb, to_host(gb0, C))});

    __half *hdinp = to_dev<__half>(dinp), *hdout = to_dev<__half>(dout), *hinp = to_dev<__half>(inp), *hw = to_dev<__half>(w);
    float *hgw, *hgb;
    for (float** p : {&hgw, &hgb}) { cudaCheck(cudaMalloc(p, C * 4)); cudaCheck(cudaMemset(*p, 0, C * 4)); }
    task1::layernorm_backward<__half>(hdinp, hgw, hgb, hdout, hinp, hw, dmean, drstd, N, C);
    cudaCheck(cudaDeviceSynchronize());
    double e16 = std::max({nerr(to_host(hdinp, NC), ref_dinp), nerr(to_host(hgw, C), ref_gw), nerr(to_host(hgb, C), ref_gb)});

    report("K3 layernorm bwd", median_ms(base), median_ms(fast), 4.0 * NC * 4, e32, e16);
    float th = median_ms([&]() { task1::layernorm_backward<__half>(hdinp, hgw, hgb, hdout, hinp, hw, dmean, drstd, N, C); });
    printf("%-34s %9s %9.1f %8s %8.1f\n", "   (same, fp16 storage)", "", th * 1e3, "", 4.0 * NC * 2 / (th * 1e-3) / 1e9);

    for (void* p : std::vector<void*>{dinp0, dinp1, ddout, dw, dbi, dmean, drstd, scratch_out, dinput,
                                      gw0, gb0, gw1, gb1, hdinp, hdout, hinp, hw, hgw, hgb}) { cudaCheck(cudaFree(p)); }
}

// ---------------------------------------------------------------------------- K4, K5

// large inputs are generated on the device
__global__ void fill_uniform_kernel(float* x, size_t n, float lo, float hi, unsigned seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned h = (unsigned)i * 2654435761u ^ seed;
        h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
        x[i] = __half2float(__float2half(lo + (hi - lo) * (h * (1.0f / 4294967296.0f))));
    }
}
__global__ void float_to_half_kernel(__half* y, const float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        y[i] = __float2half(x[i]);
    }
}
float* dev_uniform(size_t n, float lo, float hi, unsigned seed) {
    float* d;
    cudaCheck(cudaMalloc(&d, n * sizeof(float)));
    fill_uniform_kernel<<<1024, 256>>>(d, n, lo, hi, seed);
    cudaCheck(cudaGetLastError());
    return d;
}
__half* dev_half_of(const float* x, size_t n) {
    __half* d;
    cudaCheck(cudaMalloc(&d, n * sizeof(__half)));
    float_to_half_kernel<<<1024, 256>>>(d, x, n);
    cudaCheck(cudaGetLastError());
    return d;
}
template<class T>
T* dev_zeros(size_t n) {
    T* d;
    cudaCheck(cudaMalloc(&d, n * sizeof(T)));
    cudaCheck(cudaMemset(d, 0, n * sizeof(T)));
    return d;
}

void test_softmax(int BNH, int T) {
    const size_t n = (size_t)BNH * T * T;
    const double tri = (double)BNH * T * (T + 1) / 2; // lower triangle
    const float scale = 0.125f;                        // 1/sqrt(64)

    float* pre = dev_uniform(n, -8.0f, 8.0f, 1u);
    float *att0 = dev_zeros<float>(n), *att1 = dev_zeros<float>(n);
    const int grid5 = CEIL_DIV(BNH * T * 32, 256);
    auto base = [&]() { softmax_forward_kernel5<<<grid5, 256>>>(att0, scale, pre, BNH, T); };
    auto fast = [&]() { task1::softmax_forward<float>(att1, pre, scale, BNH, T); };
    base(); fast();
    cudaCheck(cudaDeviceSynchronize());
    auto ref = to_host(att1, n);
    double e32 = nerr(ref, to_host(att0, n));
    __half *hpre = dev_half_of(pre, n), *hatt = dev_zeros<__half>(n);
    task1::softmax_forward<__half>(hatt, hpre, scale, BNH, T);
    cudaCheck(cudaDeviceSynchronize());
    double e16 = nerr(to_host(hatt, n), ref);
    report("K4 attention softmax fwd", median_ms(base, 20), median_ms(fast, 20), 2.0 * tri * 4, e32, e16);
    float th = median_ms([&]() { task1::softmax_forward<__half>(hatt, hpre, scale, BNH, T); }, 20);
    printf("%-34s %9s %9.1f %8s %8.1f\n", "   (same, fp16 storage)", "", th * 1e3, "", 2.0 * tri * 2 / (th * 1e-3) / 1e9);
    for (void* p : std::vector<void*>{pre, att0, hpre}) { cudaCheck(cudaFree(p)); }

    float* datt = dev_uniform(n, -1.0f, 1.0f, 2u);
    float *dpre0 = dev_zeros<float>(n), *dpre1 = dev_zeros<float>(n);
    auto bbase = [&]() {
        softmax_autoregressive_backward_kernel<<<dim3(T / 4, BNH), 256>>>(dpre0, datt, att1, 1, T, 0, scale);
    };
    auto bfast = [&]() { task1::softmax_backward<float>(dpre1, datt, att1, scale, BNH, T); };
    bbase(); bfast();
    cudaCheck(cudaDeviceSynchronize());
    auto bref = to_host(dpre1, n);
    double b32 = nerr(bref, to_host(dpre0, n));
    __half *hdatt = dev_half_of(datt, n), *hdpre = dev_zeros<__half>(n);
    task1::softmax_backward<__half>(hdpre, hdatt, hatt, scale, BNH, T);
    cudaCheck(cudaDeviceSynchronize());
    double b16 = nerr(to_host(hdpre, n), bref);
    report("K5 attention softmax bwd", median_ms(bbase, 20), median_ms(bfast, 20), 3.0 * tri * 4, b32, b16);
    th = median_ms([&]() { task1::softmax_backward<__half>(hdpre, hdatt, hatt, scale, BNH, T); }, 20);
    printf("%-34s %9s %9.1f %8s %8.1f\n", "   (same, fp16 storage)", "", th * 1e3, "", 3.0 * tri * 2 / (th * 1e-3) / 1e9);
    for (void* p : std::vector<void*>{att1, hatt, datt, dpre0, dpre1, hdatt, hdpre}) { cudaCheck(cudaFree(p)); }
}

// ---------------------------------------------------------------------------- K6

void test_classifier(int N, int V, int P) {
    const size_t n = (size_t)N * P;
    float* src = dev_uniform(n, -6.0f, 6.0f, 3u);
    std::vector<int> ht(N);
    std::uniform_int_distribution<int> ut(0, V - 1);
    for (auto& t : ht) { t = ut(rng); }
    int* tgt;
    cudaCheck(cudaMalloc(&tgt, N * sizeof(int)));
    cudaCheck(cudaMemcpy(tgt, ht.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    float *l0, *l1, *loss0, *loss1;
    cudaCheck(cudaMalloc(&l0, n * 4)); cudaCheck(cudaMalloc(&l1, n * 4));
    cudaCheck(cudaMalloc(&loss0, N * 4)); cudaCheck(cudaMalloc(&loss1, N * 4));
    cudaCheck(cudaMemcpy(l0, src, n * 4, cudaMemcpyDeviceToDevice));
    cudaCheck(cudaMemcpy(l1, src, n * 4, cudaMemcpyDeviceToDevice));

    auto base = [&]() { fused_classifier_kernel3<<<N, 1024>>>(l0, loss0, NULL, NULL, tgt, 1, N, V, P); };
    auto fast = [&]() { task1::fused_classifier<float>(l1, loss1, nullptr, tgt, N, V, P); };
    base(); fast();
    cudaCheck(cudaDeviceSynchronize());
    double e32 = std::max(nerr(to_host(l1, n), to_host(l0, n)), nerr(to_host(loss1, N), to_host(loss0, N)));

    // dloss = 1/N underflows fp16, so compare the fp16 path with dloss = 1
    float* ones;
    cudaCheck(cudaMalloc(&ones, N * 4));
    std::vector<float> h1(N, 1.0f);
    cudaCheck(cudaMemcpy(ones, h1.data(), N * 4, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(l1, src, n * 4, cudaMemcpyDeviceToDevice));
    task1::fused_classifier<float>(l1, loss1, ones, tgt, N, V, P);
    __half* hl = dev_half_of(src, n);
    float* hloss;
    cudaCheck(cudaMalloc(&hloss, N * 4));
    task1::fused_classifier<__half>(hl, hloss, ones, tgt, N, V, P);
    cudaCheck(cudaDeviceSynchronize());
    double e16 = std::max(nerr(to_host(hl, n), to_host(l1, n)), nerr(to_host(hloss, N), to_host(loss1, N)));

    const double bytes = 3.0 * N * V * 4;
    report("K6 fused classifier", median_ms(base, 20), median_ms(fast, 20), bytes, e32, e16);
    float th = median_ms([&]() { task1::fused_classifier<__half>(hl, hloss, ones, tgt, N, V, P); }, 20);
    printf("%-34s %9s %9.1f %8s %8.1f\n", "   (same, fp16 storage)", "", th * 1e3, "", 3.0 * N * V * 2 / (th * 1e-3) / 1e9);
    float t512 = median_ms([&]() { task1::fused_classifier<float>(l1, loss1, nullptr, tgt, N, V, P, 512); }, 20);
    printf("%-34s %9s %9.1f %8s %8.1f\n", "   (same, 512 threads/block)", "", t512 * 1e3, "", bytes / (t512 * 1e-3) / 1e9);
    for (void* p : std::vector<void*>{src, tgt, l0, l1, loss0, loss1, ones, hl, hloss}) { cudaCheck(cudaFree(p)); }
}

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 4096;
    const int C = 768;
    cudaDeviceProp prop;
    cudaCheck(cudaGetDeviceProperties(&prop, 0));
    printf("device %s, N=%d rows, C=%d\n\n", prop.name, N, C);
    printf("%-34s %9s %9s %8s %8s   %-7s   %-7s\n", "kernel", "base us", "task1 us", "speedup", "GB/s", "err32", "err16");
    test_residual_layernorm(N, C);
    test_gelu_bias(N, 4 * C);
    test_bias(N, C);
    test_bias(N, 3 * C);
    test_bias(N, 4 * C);
    test_layernorm_backward(N, C);
    const int T = N < 1024 ? N : 1024;
    test_softmax(12 * (N / T), T);
    test_classifier(N, 50257, 50304);
    printf("\n%s (%d failing)\n", failures == 0 ? "ALL PASS" : "SOME FAIL", failures);
    return failures == 0 ? 0 : 1;
}
