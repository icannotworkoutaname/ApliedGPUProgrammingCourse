/*
Profiling program for train_gpt2_fp32.cu.
Usage: ./profile_gpt2fp32cu [-b B] [-t T] [-l num_layers] [-n profiled_steps]
*/
#define TESTING
#include "train_gpt2_fp32.cu"
#include <cuda_profiler_api.h>

int main(int argc, char *argv[]) {
    int B = 4, T = 1024, L = -1, steps = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (argv[i][0] != '-') { continue; }
        if (argv[i][1] == 'b') { B = atoi(argv[i+1]); }
        else if (argv[i][1] == 't') { T = atoi(argv[i+1]); }
        else if (argv[i][1] == 'l') { L = atoi(argv[i+1]); }
        else if (argv[i][1] == 'n') { steps = atoi(argv[i+1]); }
    }

    cudaCheck(cudaSetDevice(0));
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, 0);
    cublasCheck(cublasCreate(&cublas_handle));
    // as in train_gpt2_fp32.cu
    int enable_tf32 = deviceProp.major >= 8 ? 1 : 0;
    cublas_compute_type = enable_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    cublasCheck(cublasSetMathMode(cublas_handle, enable_tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));

    GPT2 model;
    gpt2_build_from_checkpoint(&model, "gpt2_124M.bin");
    if (L > 0) { model.config.num_layers = L; }
    printf("device %s | TF32 %s | B %d T %d layers %d steps %d\n", deviceProp.name,
           enable_tf32 ? "on" : "off", B, T, model.config.num_layers, steps);

    int V = model.config.vocab_size;
    int* x = (int*)mallocCheck(B * T * sizeof(int));
    int* y = (int*)mallocCheck(B * T * sizeof(int));
    for (int i = 0; i < B * T; i++) { x[i] = i % V; y[i] = (i + 1) % V; }

    // warm-up step
    gpt2_forward(&model, x, y, B, T);
    gpt2_zero_grad(&model);
    gpt2_backward(&model);
    gpt2_update(&model, 1e-4f, 0.9f, 0.999f, 1e-8f, 0.0f, 1);
    cudaCheck(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    cudaCheck(cudaEventCreate(&start));
    cudaCheck(cudaEventCreate(&stop));
    cudaCheck(cudaProfilerStart());
    cudaCheck(cudaEventRecord(start));
    for (int s = 0; s < steps; s++) {
        gpt2_forward(&model, x, y, B, T);
        gpt2_zero_grad(&model);
        gpt2_backward(&model);
        gpt2_update(&model, 1e-4f, 0.9f, 0.999f, 1e-8f, 0.0f, s + 2);
    }
    cudaCheck(cudaEventRecord(stop));
    cudaCheck(cudaEventSynchronize(stop));
    cudaCheck(cudaProfilerStop());
    float ms = 0.0f;
    cudaCheck(cudaEventElapsedTime(&ms, start, stop));
    printf("mean step time %.3f ms (%d steps), loss %f\n", ms / steps, steps, model.mean_loss);

    size_t free_b = 0, total_b = 0;
    cudaCheck(cudaMemGetInfo(&free_b, &total_b));
    printf("device memory in use %zu MiB of %zu MiB\n", (total_b - free_b) >> 20, total_b >> 20);

    free(x); free(y);
    gpt2_free(&model);
    cublasCheck(cublasDestroy(cublas_handle));
    return 0;
}
