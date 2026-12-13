# **GPU Project Proposal: Optimizing llm.c**

**Group Members:** Yuanyu Zhang, Hongen Wang, Xinyang Li

## **Project Scope**

**Group A:** Profiling and Optimization; Reduced Precision (FP16); Tensor Cores, accessed through cuBLAS. **Group B:** llm.c, GPT-2 training in C/CUDA (Tier 1).

We start from train\_gpt2\_fp32.cu; the mainline train\_gpt2.cu relies on BF16, which the T4 lacks in hardware. In the FP32 version every matrix multiplication runs on CUDA cores, leaving the T4's FP16 Tensor Cores idle. Our goal is a shorter training step for GPT-2 124M with validation loss close to the FP32 baseline.

## **Initial Design**

* **Task 1, profiling and kernels.** Nsight Systems and Nsight Compute (through profile\_gpt2.cu) locate the hot spots. The heaviest non-GEMM kernels, likely layernorm, softmax and fused\_classifier3, get fusion and vectorized loads, prototyped in dev/cuda/ first.  
* **Task 2, Tensor Core GEMMs.** matmul\_forward\_kernel4 and the cublasSgemm calls in the backward pass and attention move to cublasGemmEx or cuBLASLt with FP16 inputs and FP32 accumulation. We compare operand layouts and algorithm choices.  
* **Task 3, reduced precision.** Parameters and activations are stored in FP16. adamw keeps FP32 master weights; loss scaling and FP32 reductions guard accuracy.

## **Evaluation Plan**

* **Setup:** Colab free tier, NVIDIA T4 (16 GB, FP16 Tensor Cores, no BF16/TF32). GPT-2 124M from gpt2\_124M.bin, trained on tinyshakespeare with fixed batch size, sequence length and seed.  
* **Metrics:** time per step, tokens/s, per-kernel time share, GEMM TFLOPS, DRAM throughput and peak memory; loss curves against FP32; correctness via test\_gpt2\_fp32.cu.  
* **Ablation:** baseline → \+ Tensor Core GEMMs → \+ FP16 storage → \+ kernel optimizations.

## **Time Plan**

| Dates | Yuanyu Zhang | Xinyang Li | Hongen Wang |
| :---- | :---- | :---- | :---- |
| Nov 13–22 | Baseline, profiling | Run baseline | Run baseline |
| Nov 23 – Dec 20 | Task 1: kernels | Task 2: GEMMs | Task 3: FP16 |
| Dec 21 – Jan 3 | Re-profile final build | Merge, README | Ablation figures |
| Jan 4–10 | Report, slides, Q\&A | Report, slides, Q\&A | Report, slides, Q\&A |

