/*
Per-tensor gradient check against the PyTorch debug state, TF32 off:
rel = max|ours - pytorch| / max|pytorch|.
*/
#define TESTING
#include "../../train_gpt2_fp32.cu"

static const char* names[NUM_PARAMETER_TENSORS] = {
    "wte", "wpe", "ln1w", "ln1b", "qkvw", "qkvb", "attprojw", "attprojb",
    "ln2w", "ln2b", "fcw", "fcb", "fcprojw", "fcprojb", "lnfw", "lnfb"};

int main() {
    cudaCheck(cudaSetDevice(0));
    cublasCheck(cublasCreate(&cublas_handle));
    cublas_compute_type = CUBLAS_COMPUTE_32F;
    cublasCheck(cublasSetMathMode(cublas_handle, CUBLAS_DEFAULT_MATH)); // TF32 off

    GPT2 model;
    gpt2_build_from_checkpoint(&model, "gpt2_124M.bin");

    FILE* f = fopenCheck("gpt2_124M_debug_state.bin", "rb");
    int header[256];
    freadCheck(header, sizeof(int), 256, f);
    if (header[0] != 20240327 || header[1] != 2) { printf("bad debug state file\n"); return 1; }
    int B = header[2], T = header[3], V = model.config.vocab_size;
    int* x = (int*)mallocCheck(B * T * sizeof(int));
    int* y = (int*)mallocCheck(B * T * sizeof(int));
    float* logits = (float*)mallocCheck((size_t)B * T * V * sizeof(float));
    float loss_ref;
    float* g_ref = (float*)mallocCheck(model.num_parameters * sizeof(float));
    freadCheck(x, sizeof(int), B * T, f);
    freadCheck(y, sizeof(int), B * T, f);
    freadCheck(logits, sizeof(float), (size_t)B * T * V, f);
    freadCheck(&loss_ref, sizeof(float), 1, f);
    freadCheck(g_ref, sizeof(float), model.num_parameters, f);
    fcloseCheck(f);

    gpt2_forward(&model, x, y, B, T);
    gpt2_zero_grad(&model);
    gpt2_backward(&model);
    cudaCheck(cudaDeviceSynchronize());

    float* g = (float*)mallocCheck(model.num_parameters * sizeof(float));
    cudaCheck(cudaMemcpy(g, model.grads_memory, model.num_parameters * sizeof(float), cudaMemcpyDeviceToHost));

    printf("build: %s, B=%d T=%d, loss %.6f (pytorch %.6f)\n", USE_TASK1 ? "task1" : "base", B, T, model.mean_loss, loss_ref);
    printf("%-10s %12s %12s %10s\n", "tensor", "max|ref|", "max|diff|", "rel");
    size_t off = 0;
    double worst = 0.0;
    for (int t = 0; t < NUM_PARAMETER_TENSORS; t++) {
        double mref = 0.0, mdiff = 0.0;
        for (size_t i = off; i < off + model.param_sizes[t]; i++) {
            mref = fmax(mref, fabs(g_ref[i]));
            mdiff = fmax(mdiff, fabs(g[i] - g_ref[i]));
        }
        double rel = mdiff / (mref > 0 ? mref : 1.0);
        worst = fmax(worst, rel);
        printf("%-10s %12.3e %12.3e %10.2e\n", names[t], mref, mdiff, rel);
        off += model.param_sizes[t];
    }
    printf("worst rel %.2e\n", worst);
    return 0;
}
