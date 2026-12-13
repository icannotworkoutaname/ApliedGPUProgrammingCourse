/*
Task 1 kernels for train_gpt2_fp32.cu. floatX = float or __half; accumulation,
mean/rstd and parameter gradients are FP32.

  K1 residual_layernorm_forward  residual add + LayerNorm
  K2 bias_backward               dbias
     gelu_backward_bias          GELU backward + dbias
  K3 layernorm_backward
  K4 softmax_forward             causal attention softmax
  K5 softmax_backward
  K6 fused_classifier            softmax + loss + dlogits
*/
#pragma once
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace task1 {

#define TASK1_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "[task1 CUDA error] %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(EXIT_FAILURE); } } while (0)

// ----------------------------------------------------------------------------
// helpers

// 4 floats or 8 halves
template<class T>
struct alignas(16) Packed128 {
    static constexpr int size = 16 / sizeof(T);
    T payload[size];
    __device__ __forceinline__ T& operator[](int i) { return payload[i]; }
    __device__ __forceinline__ const T& operator[](int i) const { return payload[i]; }
};

template<class T>
__device__ __forceinline__ Packed128<T> load128(const T* p) {
    return *reinterpret_cast<const Packed128<T>*>(p);
}
// evict-first variants
template<class T>
__device__ __forceinline__ Packed128<T> load128cs(const T* p) {
    int4 bits = __ldcs(reinterpret_cast<const int4*>(p));
    Packed128<T> r;
    memcpy(&r, &bits, sizeof(bits));
    return r;
}
template<class T>
__device__ __forceinline__ void store128(T* p, const Packed128<T>& v) {
    *reinterpret_cast<Packed128<T>*>(p) = v;
}
template<class T>
__device__ __forceinline__ void store128cs(T* p, const Packed128<T>& v) {
    int4 bits;
    memcpy(&bits, &v, sizeof(bits));
    __stcs(reinterpret_cast<int4*>(p), bits);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffff, v, o); }
    return v;
}

// same formula as gelu_backward_kernel in train_gpt2_fp32.cu
__device__ __forceinline__ float gelu_grad(float x) {
    const float s = 0.7978845608028654f; // sqrt(2/pi)
    float cube = 0.044715f * x * x * x;
    float tanh_arg = s * (x + cube);
    float tanh_out = tanhf(tanh_arg);
    float cosh_out = coshf(tanh_arg);
    float sech_out = 1.0f / (cosh_out * cosh_out);
    return 0.5f * (1.0f + tanh_out) + x * 0.5f * sech_out * s * (1.0f + 3.0f * 0.044715f * x * x);
}

inline int device_attr(cudaDeviceAttr a) {
    int dev = 0, v = 0;
    TASK1_CHECK(cudaGetDevice(&dev));
    TASK1_CHECK(cudaDeviceGetAttribute(&v, a, dev));
    return v;
}
inline int num_sms() { static int n = device_attr(cudaDevAttrMultiProcessorCount); return n; }
inline int max_threads_per_sm() { static int n = device_attr(cudaDevAttrMaxThreadsPerMultiProcessor); return n; }

// partial sums of bias_backward
inline float* scratch_floats(size_t n) {
    static float* buf = nullptr;
    static size_t cap = 0;
    if (n > cap) {
        if (buf != nullptr) { TASK1_CHECK(cudaFree(buf)); }
        TASK1_CHECK(cudaMalloc(&buf, n * sizeof(float)));
        cap = n;
    }
    return buf;
}

// ----------------------------------------------------------------------------
// K1: residual = inp1 + inp2, normed = LN(residual). inp2 == nullptr: plain LN of inp1.
// One warp per row, row staged in shared memory.

template<typename floatX>
__global__ void __launch_bounds__(256)
residual_layernorm_forward_kernel(floatX* __restrict__ residual, floatX* __restrict__ normed,
                                  float* __restrict__ mean, float* __restrict__ rstd,
                                  const floatX* __restrict__ inp1, const floatX* __restrict__ inp2,
                                  const floatX* __restrict__ weight, const floatX* __restrict__ bias,
                                  int N, int C) {
    using x128 = Packed128<floatX>;
    constexpr int S = x128::size;
    extern __shared__ float4 smem4[];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * (blockDim.x / 32) + warp;
    if (row >= N) { return; }
    float* xs = reinterpret_cast<float*>(smem4) + (size_t)warp * C;
    const size_t off = (size_t)row * C;

    float sum = 0.0f;
    for (int c = lane * S; c < C; c += 32 * S) {
        x128 a = load128cs(inp1 + off + c);
        float v[S];
        if (inp2 != nullptr) {
            x128 b = load128cs(inp2 + off + c);
            x128 r;
            #pragma unroll
            for (int k = 0; k < S; k++) {
                r[k] = (floatX)((float)a[k] + (float)b[k]);
                v[k] = (float)r[k];
            }
            store128(residual + off + c, r);
        } else {
            #pragma unroll
            for (int k = 0; k < S; k++) { v[k] = (float)a[k]; }
        }
        #pragma unroll
        for (int k = 0; k < S; k += 4) {
            *reinterpret_cast<float4*>(xs + c + k) = make_float4(v[k], v[k + 1], v[k + 2], v[k + 3]);
            sum += (v[k] + v[k + 1]) + (v[k + 2] + v[k + 3]);
        }
    }
    __syncwarp();
    const float m = warp_sum(sum) / C;

    float var = 0.0f;
    for (int c = lane; c < C; c += 32) {
        float d = xs[c] - m;
        var += d * d;
    }
    const float s = rsqrtf(warp_sum(var) / C + 1e-5f);

    for (int c = lane * S; c < C; c += 32 * S) {
        x128 w = load128(weight + c);
        x128 b = load128(bias + c);
        x128 o;
        #pragma unroll
        for (int k = 0; k < S; k += 4) {
            float4 x4 = *reinterpret_cast<const float4*>(xs + c + k);
            o[k]     = (floatX)(s * (x4.x - m) * (float)w[k]     + (float)b[k]);
            o[k + 1] = (floatX)(s * (x4.y - m) * (float)w[k + 1] + (float)b[k + 1]);
            o[k + 2] = (floatX)(s * (x4.z - m) * (float)w[k + 2] + (float)b[k + 2]);
            o[k + 3] = (floatX)(s * (x4.w - m) * (float)w[k + 3] + (float)b[k + 3]);
        }
        store128cs(normed + off + c, o);
    }
    if (lane == 0) {
        if (mean != nullptr) { __stcs(mean + row, m); }
        if (rstd != nullptr) { __stcs(rstd + row, s); }
    }
}

template<typename floatX>
void residual_layernorm_forward(floatX* residual, floatX* normed, float* mean, float* rstd,
                                const floatX* inp1, const floatX* inp2,
                                const floatX* weight, const floatX* bias,
                                int N, int C, cudaStream_t stream = 0) {
    constexpr int block_size = 256;
    constexpr int warps = block_size / 32;
    assert(C % Packed128<floatX>::size == 0 && C % 4 == 0);
    const size_t smem = (size_t)warps * C * sizeof(float);
    if (smem > 48 * 1024) {
        TASK1_CHECK(cudaFuncSetAttribute(residual_layernorm_forward_kernel<floatX>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    }
    const int grid = (N + warps - 1) / warps;
    residual_layernorm_forward_kernel<floatX><<<grid, block_size, smem, stream>>>(
        residual, normed, mean, rstd, inp1, inp2, weight, bias, N, C);
    TASK1_CHECK(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// K2: dbias += column sums of dout; with GELU, dout = gelu'(pre_gelu) * dout first.
// Per-block partial sums, then a fixed-order finalize.

template<typename floatX, bool GELU, int BY>
__global__ void __launch_bounds__(32 * BY)
bias_backward_kernel(float* __restrict__ partial, floatX* dout, const floatX* __restrict__ pre_gelu,
                     int N, int OC) {
    using x128 = Packed128<floatX>;
    constexpr int S = x128::size;
    __shared__ float sm[BY][32 * S];
    const int col = (blockIdx.x * 32 + threadIdx.x) * S;

    float acc[S];
    #pragma unroll
    for (int k = 0; k < S; k++) { acc[k] = 0.0f; }

    if (col < OC) {
        for (int r = blockIdx.y * BY + threadIdx.y; r < N; r += gridDim.y * BY) {
            const size_t o = (size_t)r * OC + col;
            x128 d = load128(dout + o);
            if constexpr (GELU) {
                x128 x = load128cs(pre_gelu + o);
                #pragma unroll
                for (int k = 0; k < S; k++) { d[k] = (floatX)(gelu_grad((float)x[k]) * (float)d[k]); }
                store128(dout + o, d);
            }
            #pragma unroll
            for (int k = 0; k < S; k++) { acc[k] += (float)d[k]; }
        }
    }
    #pragma unroll
    for (int k = 0; k < S; k++) { sm[threadIdx.y][threadIdx.x * S + k] = acc[k]; }
    __syncthreads();
    if (threadIdx.y == 0 && col < OC) {
        #pragma unroll
        for (int k = 0; k < S; k++) {
            float t = 0.0f;
            #pragma unroll
            for (int y = 0; y < BY; y++) { t += sm[y][threadIdx.x * S + k]; }
            partial[(size_t)blockIdx.y * OC + col + k] = t;
        }
    }
}

__global__ void bias_finalize_kernel(float* __restrict__ dbias, const float* __restrict__ partial, int GY, int OC) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= OC) { return; }
    float t = 0.0f;
    for (int y = 0; y < GY; y++) { t += partial[(size_t)y * OC + c]; }
    dbias[c] += t;
}

template<typename floatX, bool GELU>
void bias_backward_impl(float* dbias, floatX* dout, const floatX* pre_gelu, int N, int OC, cudaStream_t stream) {
    constexpr int BY = 8;
    constexpr int S = Packed128<floatX>::size;
    assert(OC % S == 0);
    const int gx = (OC + 32 * S - 1) / (32 * S);
    const int target_blocks = 2 * num_sms() * (max_threads_per_sm() / (32 * BY));
    int gy = target_blocks / gx;
    gy = gy < 1 ? 1 : gy;
    const int max_gy = (N + BY - 1) / BY;
    gy = gy > max_gy ? max_gy : gy;
    float* partial = scratch_floats((size_t)gy * OC);
    bias_backward_kernel<floatX, GELU, BY><<<dim3(gx, gy), dim3(32, BY), 0, stream>>>(partial, dout, pre_gelu, N, OC);
    TASK1_CHECK(cudaGetLastError());
    bias_finalize_kernel<<<(OC + 255) / 256, 256, 0, stream>>>(dbias, partial, gy, OC);
    TASK1_CHECK(cudaGetLastError());
}

// dout: N x OC
template<typename floatX>
void bias_backward(float* dbias, const floatX* dout, int N, int OC, cudaStream_t stream = 0) {
    bias_backward_impl<floatX, false>(dbias, const_cast<floatX*>(dout), nullptr, N, OC, stream);
}

// in place on dinout
template<typename floatX>
void gelu_backward_bias(floatX* dinout, const floatX* pre_gelu, float* dbias, int N, int OC, cudaStream_t stream = 0) {
    bias_backward_impl<floatX, true>(dbias, dinout, pre_gelu, N, OC, stream);
}

// ----------------------------------------------------------------------------
// K3: LayerNorm backward, accumulating into dinp, dweight, dbias.
// Persistent grid, one warp per row, rows in registers.

template<typename floatX, int CHUNKS>
__global__ void __launch_bounds__(256)
layernorm_backward_kernel(floatX* __restrict__ dinp, float* __restrict__ dweight, float* __restrict__ dbias,
                          const floatX* __restrict__ dout, const floatX* __restrict__ inp,
                          const floatX* __restrict__ weight,
                          const float* __restrict__ mean, const float* __restrict__ rstd,
                          int N, int C) {
    using x128 = Packed128<floatX>;
    constexpr int S = x128::size;
    extern __shared__ float sh[]; // [0, C): dbias, [C, 2C): dweight
    for (int i = threadIdx.x; i < 2 * C; i += blockDim.x) { sh[i] = 0.0f; }
    __syncthreads();

    const int lane = threadIdx.x % 32;
    const int warps_per_block = blockDim.x / 32;
    const int first_row = blockIdx.x * warps_per_block + threadIdx.x / 32;
    const int row_stride = gridDim.x * warps_per_block;

    float dw[CHUNKS][S], db[CHUNKS][S];
    #pragma unroll
    for (int i = 0; i < CHUNKS; i++) {
        #pragma unroll
        for (int k = 0; k < S; k++) { dw[i][k] = 0.0f; db[i][k] = 0.0f; }
    }

    for (int row = first_row; row < N; row += row_stride) {
        const size_t off = (size_t)row * C;
        const float m = mean[row];
        const float s = rstd[row];
        x128 d[CHUNKS], x[CHUNKS];
        #pragma unroll
        for (int i = 0; i < CHUNKS; i++) {
            const int c = (i * 32 + lane) * S;
            d[i] = load128cs(dout + off + c);
            x[i] = load128cs(inp + off + c);
        }
        float sum_dn = 0.0f, sum_dn_n = 0.0f;
        #pragma unroll
        for (int i = 0; i < CHUNKS; i++) {
            const x128 w = load128(weight + (i * 32 + lane) * S);
            #pragma unroll
            for (int k = 0; k < S; k++) {
                const float dv = (float)d[i][k];
                const float n = ((float)x[i][k] - m) * s;
                const float dn = (float)w[k] * dv;
                sum_dn += dn;
                sum_dn_n += dn * n;
                db[i][k] += dv;
                dw[i][k] += n * dv;
            }
        }
        const float mean_dn = warp_sum(sum_dn) / C;
        const float mean_dn_n = warp_sum(sum_dn_n) / C;
        #pragma unroll
        for (int i = 0; i < CHUNKS; i++) {
            const int c = (i * 32 + lane) * S;
            const x128 w = load128(weight + c);
            x128 di = load128(dinp + off + c);
            #pragma unroll
            for (int k = 0; k < S; k++) {
                const float n = ((float)x[i][k] - m) * s;
                const float dn = (float)w[k] * (float)d[i][k];
                di[k] = (floatX)((float)di[k] + (dn - mean_dn - n * mean_dn_n) * s);
            }
            store128(dinp + off + c, di);
        }
    }

    #pragma unroll
    for (int i = 0; i < CHUNKS; i++) {
        const int c = (i * 32 + lane) * S;
        #pragma unroll
        for (int k = 0; k < S; k++) {
            atomicAdd(&sh[c + k], db[i][k]);
            atomicAdd(&sh[C + c + k], dw[i][k]);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        atomicAdd(&dbias[i], sh[i]);
        atomicAdd(&dweight[i], sh[C + i]);
    }
}

template<typename floatX, int CHUNKS>
void layernorm_backward_launch(floatX* dinp, float* dweight, float* dbias,
                               const floatX* dout, const floatX* inp, const floatX* weight,
                               const float* mean, const float* rstd, int N, int C, cudaStream_t stream) {
    constexpr int block_size = 256;
    const size_t smem = 2 * (size_t)C * sizeof(float);
    static int blocks_per_sm = 0;
    if (blocks_per_sm == 0) {
        TASK1_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, layernorm_backward_kernel<floatX, CHUNKS>, block_size, smem));
        if (blocks_per_sm < 1) { blocks_per_sm = 1; }
    }
    int grid = blocks_per_sm * num_sms();
    const int needed = (N + block_size / 32 - 1) / (block_size / 32);
    grid = grid > needed ? needed : grid;
    layernorm_backward_kernel<floatX, CHUNKS><<<grid, block_size, smem, stream>>>(
        dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C);
    TASK1_CHECK(cudaGetLastError());
}

template<typename floatX>
void layernorm_backward(floatX* dinp, float* dweight, float* dbias,
                        const floatX* dout, const floatX* inp, const floatX* weight,
                        const float* mean, const float* rstd, int N, int C, cudaStream_t stream = 0) {
    constexpr int S = Packed128<floatX>::size;
    if (C % (32 * S) != 0) {
        fprintf(stderr, "task1::layernorm_backward needs C %% %d == 0, got C=%d\n", 32 * S, C);
        exit(EXIT_FAILURE);
    }
    switch (C / (32 * S)) {
        case 1: layernorm_backward_launch<floatX, 1>(dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C, stream); break;
        case 2: layernorm_backward_launch<floatX, 2>(dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C, stream); break;
        case 3: layernorm_backward_launch<floatX, 3>(dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C, stream); break;
        case 4: layernorm_backward_launch<floatX, 4>(dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C, stream); break;
        case 5: layernorm_backward_launch<floatX, 5>(dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C, stream); break;
        case 6: layernorm_backward_launch<floatX, 6>(dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C, stream); break;
        case 8: layernorm_backward_launch<floatX, 8>(dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C, stream); break;
        default:
            fprintf(stderr, "task1::layernorm_backward: C=%d not instantiated\n", C);
            exit(EXIT_FAILURE);
    }
}

// ----------------------------------------------------------------------------
// K4/K5: causal softmax over (B*NH, T, T). One warp per row, row in registers.
// Writes columns 0..t only; the upper triangle must stay zero.

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o)); }
    return v;
}

template<typename floatX, int CHUNKS>
__global__ void __launch_bounds__(256)
softmax_forward_kernel(floatX* __restrict__ att, const floatX* __restrict__ preatt,
                       float scale, int rows, int T) {
    using x128 = Packed128<floatX>;
    constexpr int S = x128::size;
    const int lane = threadIdx.x % 32;
    // longest rows first
    const int row = (gridDim.x - 1 - blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) { return; }
    const int t = row % T;
    const int nchunk = t / S + 1;
    const size_t off = (size_t)row * T;

    float v[CHUNKS][S];
    float m = -INFINITY;
    #pragma unroll
    for (int i = 0; i < CHUNKS; i++) {
        const int c = i * 32 + lane;
        if (c < nchunk) {
            const x128 p = load128cs(preatt + off + c * S);
            #pragma unroll
            for (int k = 0; k < S; k++) {
                v[i][k] = (c * S + k <= t) ? (float)p[k] : -INFINITY;
                m = fmaxf(m, v[i][k]);
            }
        }
    }
    m = warp_max(m);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < CHUNKS; i++) {
        if (i * 32 + lane < nchunk) {
            #pragma unroll
            for (int k = 0; k < S; k++) {
                v[i][k] = expf(scale * (v[i][k] - m));
                sum += v[i][k];
            }
        }
    }
    const float norm = 1.0f / warp_sum(sum);
    #pragma unroll
    for (int i = 0; i < CHUNKS; i++) {
        const int c = i * 32 + lane;
        if (c < nchunk) {
            x128 o;
            #pragma unroll
            for (int k = 0; k < S; k++) { o[k] = (floatX)(v[i][k] * norm); }
            store128cs(att + off + c * S, o);
        }
    }
}

template<typename floatX, int CHUNKS>
__global__ void __launch_bounds__(256)
softmax_backward_kernel(floatX* __restrict__ dpreatt, const floatX* __restrict__ datt,
                        const floatX* __restrict__ att, float scale, int rows, int T) {
    using x128 = Packed128<floatX>;
    constexpr int S = x128::size;
    const int lane = threadIdx.x % 32;
    const int row = (gridDim.x - 1 - blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) { return; }
    const int t = row % T;
    const int nchunk = t / S + 1;
    const size_t off = (size_t)row * T;

    x128 a[CHUNKS], d[CHUNKS];
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < CHUNKS; i++) {
        const int c = i * 32 + lane;
        if (c < nchunk) {
            a[i] = load128cs(att + off + c * S);
            d[i] = load128cs(datt + off + c * S);
            #pragma unroll
            for (int k = 0; k < S; k++) {
                if (c * S + k <= t) { s += (float)a[i][k] * (float)d[i][k]; }
            }
        }
    }
    s = warp_sum(s);
    #pragma unroll
    for (int i = 0; i < CHUNKS; i++) {
        const int c = i * 32 + lane;
        if (c < nchunk) {
            x128 o;
            #pragma unroll
            for (int k = 0; k < S; k++) {
                o[k] = (c * S + k <= t) ? (floatX)(scale * (float)a[i][k] * ((float)d[i][k] - s)) : (floatX)0.0f;
            }
            store128cs(dpreatt + off + c * S, o);
        }
    }
}

template<typename floatX, int CHUNKS>
void softmax_launch(bool backward, floatX* out, const floatX* in1, const floatX* in2,
                    float scale, int rows, int T, cudaStream_t stream) {
    constexpr int block_size = 256;
    const int grid = (rows + block_size / 32 - 1) / (block_size / 32);
    if (backward) {
        softmax_backward_kernel<floatX, CHUNKS><<<grid, block_size, 0, stream>>>(out, in1, in2, scale, rows, T);
    } else {
        softmax_forward_kernel<floatX, CHUNKS><<<grid, block_size, 0, stream>>>(out, in1, scale, rows, T);
    }
    TASK1_CHECK(cudaGetLastError());
}

template<typename floatX>
void softmax_dispatch(bool backward, floatX* out, const floatX* in1, const floatX* in2,
                      float scale, int BNH, int T, cudaStream_t stream) {
    constexpr int S = Packed128<floatX>::size;
    const int chunks = (T + 32 * S - 1) / (32 * S);
    if (T % S != 0 || chunks > 8) {
        fprintf(stderr, "task1::softmax needs T %% %d == 0 and T <= %d, got T=%d\n", S, 8 * 32 * S, T);
        exit(EXIT_FAILURE);
    }
    const int rows = BNH * T;
    if (chunks <= 1)      { softmax_launch<floatX, 1>(backward, out, in1, in2, scale, rows, T, stream); }
    else if (chunks <= 2) { softmax_launch<floatX, 2>(backward, out, in1, in2, scale, rows, T, stream); }
    else if (chunks <= 4) { softmax_launch<floatX, 4>(backward, out, in1, in2, scale, rows, T, stream); }
    else                  { softmax_launch<floatX, 8>(backward, out, in1, in2, scale, rows, T, stream); }
}

template<typename floatX>
void softmax_forward(floatX* att, const floatX* preatt, float scale, int BNH, int T, cudaStream_t stream = 0) {
    softmax_dispatch<floatX>(false, att, preatt, nullptr, scale, BNH, T, stream);
}

template<typename floatX>
void softmax_backward(floatX* dpreatt, const floatX* datt, const floatX* att, float scale, int BNH, int T,
                      cudaStream_t stream = 0) {
    softmax_dispatch<floatX>(true, dpreatt, datt, att, scale, BNH, T, stream);
}

// ----------------------------------------------------------------------------
// K6: losses = -log softmax(logits)[target]; logits <- (softmax - onehot) * dloss.
// One block per row; pass 1 back to front, pass 2 front to back. Padding V..P-1 untouched.

template<typename floatX>
__global__ void __launch_bounds__(1024)
fused_classifier_kernel(floatX* __restrict__ logits, float* __restrict__ losses,
                        const float* __restrict__ dlosses, const int* __restrict__ targets,
                        int N, int V, int P) {
    using x128 = Packed128<floatX>;
    constexpr int S = x128::size;
    __shared__ float sh_max[32];
    __shared__ float sh_sum[32];
    const int row = blockIdx.x;
    floatX* x = logits + (size_t)row * P;
    const int nfull = V / S;

    float m = -INFINITY, s = 0.0f;
    for (int c = nfull - 1 - (int)threadIdx.x; c >= 0; c -= blockDim.x) {
        const x128 p = load128(x + c * S);
        float cm = (float)p[0];
        #pragma unroll
        for (int k = 1; k < S; k++) { cm = fmaxf(cm, (float)p[k]); }
        if (cm > m) { s *= expf(m - cm); m = cm; }
        #pragma unroll
        for (int k = 0; k < S; k++) { s += expf((float)p[k] - m); }
    }
    for (int j = nfull * S + threadIdx.x; j < V; j += blockDim.x) {
        const float v = (float)x[j];
        if (v > m) { s *= expf(m - v); m = v; }
        s += expf(v - m);
    }

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nwarps = blockDim.x / 32;
    float r = warp_max(m);
    if (lane == 0) { sh_max[warp] = r; }
    __syncthreads();
    const float gmax = warp_max(lane < nwarps ? sh_max[lane] : -INFINITY);
    s *= expf(m - gmax);
    r = warp_sum(s);
    if (lane == 0) { sh_sum[warp] = r; }
    __syncthreads();
    const float inv_sum = 1.0f / warp_sum(lane < nwarps ? sh_sum[lane] : 0.0f);

    const int ix = targets[row];
    const float dloss = dlosses != nullptr ? dlosses[row] : 1.0f / N;
    for (int c = threadIdx.x; c < nfull; c += blockDim.x) {
        const x128 p = load128cs(x + c * S);
        x128 o;
        #pragma unroll
        for (int k = 0; k < S; k++) {
            float prob = expf((float)p[k] - gmax) * inv_sum;
            if (c * S + k == ix) { losses[row] = -logf(prob); prob -= 1.0f; }
            o[k] = (floatX)(prob * dloss);
        }
        store128(x + c * S, o);
    }
    for (int j = nfull * S + threadIdx.x; j < V; j += blockDim.x) {
        float prob = expf((float)x[j] - gmax) * inv_sum;
        if (j == ix) { losses[row] = -logf(prob); prob -= 1.0f; }
        x[j] = (floatX)(prob * dloss);
    }
}

// dlosses == nullptr: dloss = 1/N
template<typename floatX>
void fused_classifier(floatX* logits, float* losses, const float* dlosses, const int* targets,
                      int N, int V, int P, int block_size = 1024, cudaStream_t stream = 0) {
    constexpr int S = Packed128<floatX>::size;
    if (P % S != 0) {
        fprintf(stderr, "task1::fused_classifier needs P %% %d == 0, got P=%d\n", S, P);
        exit(EXIT_FAILURE);
    }
    fused_classifier_kernel<floatX><<<N, block_size, 0, stream>>>(logits, losses, dlosses, targets, N, V, P);
    TASK1_CHECK(cudaGetLastError());
}

} // namespace task1
