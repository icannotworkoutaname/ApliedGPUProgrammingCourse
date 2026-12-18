// HW4 Bonus: 1D heat equation with cuSPARSE (SpMV), cuBLAS (axpy, nrm2) and
// Unified Memory. Completed from the official hw4-heat-template.cu.
// Usage: ./heat <dimX> <nsteps> [prefetch=1]
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <cusparse.h>
#include <cublas_v2.h>
#include <thrust/device_ptr.h>
#include <thrust/sequence.h>

#define gpuCheck(stmt)                                 \
  do                                                   \
  {                                                    \
    cudaError_t err = stmt;                            \
    if (err != cudaSuccess)                            \
    {                                                  \
      printf("ERROR. Failed to run stmt %s: %s\n", #stmt, \
             cudaGetErrorString(err));                 \
      exit(EXIT_FAILURE);                              \
    }                                                  \
  } while (0)

// Macro to check the cuBLAS status
#define cublasCheck(stmt)                                     \
  do                                                          \
  {                                                           \
    cublasStatus_t err = stmt;                                \
    if (err != CUBLAS_STATUS_SUCCESS)                         \
    {                                                         \
      printf("ERROR. Failed to run cuBLAS stmt %s\n", #stmt); \
      exit(EXIT_FAILURE);                                     \
    }                                                         \
  } while (0)

// Macro to check the cuSPARSE status
#define cusparseCheck(stmt)                                     \
  do                                                            \
  {                                                             \
    cusparseStatus_t err = stmt;                                \
    if (err != CUSPARSE_STATUS_SUCCESS)                         \
    {                                                           \
      printf("ERROR. Failed to run cuSPARSE stmt %s: %s\n", #stmt, \
             cusparseGetErrorString(err));                      \
      exit(EXIT_FAILURE);                                       \
    }                                                           \
  } while (0)

struct timeval t_start, t_end;
void cputimer_start()
{
  gettimeofday(&t_start, 0);
}
void cputimer_stop(const char *info)
{
  gettimeofday(&t_end, 0);
  double time = (1000000.0 * (t_end.tv_sec - t_start.tv_sec) + t_end.tv_usec - t_start.tv_usec);
  printf("Timing - %s. \t\tElasped %.0f microseconds \n", info, time);
}

// Initialize the sparse matrix needed for the heat time step
void matrixInit(double *A, int *ArowPtr, int *AcolIndx, int dimX,
                double alpha)
{
  // Stencil from the finete difference discretization of the equation
  double stencil[] = {1, -2, 1};
  // Variable holding the position to insert a new element
  size_t ptr = 0;
  // The template never set ArowPtr[0]; managed memory is not guaranteed to be
  // zero-initialized, so set the first row pointer explicitly to 0.
  ArowPtr[0] = 0;
  // Insert a row of zeros at the beginning of the matrix
  ArowPtr[1] = ptr;
  // Fill the non zero entries of the matrix
  for (int i = 1; i < (dimX - 1); ++i)
  {
    // Insert the elements: A[i][i-1], A[i][i], A[i][i+1]
    for (int k = 0; k < 3; ++k)
    {
      // Set the value for A[i][i+k-1]
      A[ptr] = stencil[k];
      // Set the column index for A[i][i+k-1]
      AcolIndx[ptr++] = i + k - 1;
    }
    // Set the number of newly added elements
    ArowPtr[i + 1] = ptr;
  }
  // Insert a row of zeros at the end of the matrix
  ArowPtr[dimX] = ptr;
}

int main(int argc, char **argv)
{
  int device = 0;                  // Device to be used
  int dimX;                        // Dimension of the metal rod
  int nsteps;                      // Number of time steps to perform
  double alpha = 0.4;              // Diffusion coefficient
  double *temp;                    // Array to store the final time step
  double *A;                       // Sparse matrix A values in the CSR format
  int *ARowPtr;                    // Sparse matrix A row pointers in the CSR format
  int *AColIndx;                   // Sparse matrix A col values in the CSR format
  int nzv;                         // Number of non zero values in the sparse matrix
  double *tmp;                     // Temporal array of dimX for computations
  size_t bufferSize = 0;           // Buffer size needed by some routines
  void *buffer = nullptr;          // Buffer used by some routines in the libraries
  int concurrentAccessQ;           // Check if concurrent access flag is set
  int usePrefetch = 1;             // 1: prefetch managed memory, 0: no prefetch
  double zero = 0;                 // Zero constant
  double one = 1;                  // One constant
  double norm;                     // Variable for norm values
  double error;                    // Official relative error: ||temp - exact|| / ||exact||
  double errorTmpl;                // Template-comment variant: ||temp - exact|| / ||temp||
  double tempLeft = 200.;          // Left heat source applied to the rod
  double tempRight = 300.;         // Right heat source applied to the rod
  cublasHandle_t cublasHandle;     // cuBLAS handle
  cusparseHandle_t cusparseHandle; // cuSPARSE handle
  // The legacy cusparseMatDescr_t / csrmv routines were removed in CUDA 12;
  // the generic API uses a sparse matrix descriptor and two dense vectors.
  cusparseSpMatDescr_t matA;       // CSR matrix descriptor
  cusparseDnVecDescr_t vecX, vecY; // Dense vectors for SpMV

  if (argc < 3)
  {
    printf("Usage: %s <dimX> <nsteps> [prefetch=1]\n", argv[0]);
    return EXIT_FAILURE;
  }

  // Read the arguments from the command line
  dimX = atoi(argv[1]);
  nsteps = atoi(argv[2]);
  if (argc > 3)
    usePrefetch = atoi(argv[3]);
  if (dimX < 3 || nsteps < 1)
  {
    printf("ERROR: need dimX >= 3 and nsteps >= 1\n");
    return EXIT_FAILURE;
  }

  // Print input arguments
  printf("The X dimension of the grid is %d \n", dimX);
  printf("The number of time steps to perform is %d \n", nsteps);
  printf("Prefetching requested: %d \n", usePrefetch);

  // Get if the cudaDevAttrConcurrentManagedAccess flag is set
  gpuCheck(cudaDeviceGetAttribute(&concurrentAccessQ, cudaDevAttrConcurrentManagedAccess, device));
  printf("cudaDevAttrConcurrentManagedAccess = %d \n", concurrentAccessQ);

  // Calculate the number of non zero values in the sparse matrix. This number
  // is known from the structure of the sparse matrix
  nzv = 3 * dimX - 6;

  // Sizes in bytes of the managed arrays
  size_t tempBytes = sizeof(double) * dimX;
  size_t valBytes = sizeof(double) * nzv;
  size_t rowPtrBytes = sizeof(int) * (dimX + 1);
  size_t colIdxBytes = sizeof(int) * nzv;

  // Allocate the temp, tmp and the sparse matrix arrays using Unified Memory
  cputimer_start();
  gpuCheck(cudaMallocManaged(&temp, tempBytes));
  gpuCheck(cudaMallocManaged(&tmp, tempBytes));
  gpuCheck(cudaMallocManaged(&A, valBytes));
  gpuCheck(cudaMallocManaged(&AColIndx, colIdxBytes));
  gpuCheck(cudaMallocManaged(&ARowPtr, rowPtrBytes));
  cputimer_stop("Allocating device memory");

  // Check if concurrentAccessQ is non zero in order to prefetch memory.
  // The CLI flag can disable prefetching (e.g. to compare page-faulting runs).
  int prefetchEnabled = concurrentAccessQ && usePrefetch;

  if (prefetchEnabled)
  {
    cputimer_start();
    // Prefetch A asynchronously to the CPU before matrixInit writes it.
    cudaMemLocation cpuLoc = {cudaMemLocationTypeHost, 0};
    gpuCheck(cudaMemPrefetchAsync(A, valBytes, cpuLoc, 0, 0));
    gpuCheck(cudaDeviceSynchronize());
    cputimer_stop("Prefetching GPU memory to the host");
  }

  // Initialize the sparse matrix
  cputimer_start();
  matrixInit(A, ARowPtr, AColIndx, dimX, alpha);
  cputimer_stop("Initializing the sparse matrix on the host");

  // Initiliaze the boundary conditions for the heat equation
  cputimer_start();
  memset(temp, 0, sizeof(double) * dimX);
  temp[0] = tempLeft;
  temp[dimX - 1] = tempRight;
  cputimer_stop("Initializing memory on the host");

  if (prefetchEnabled)
  {
    cputimer_start();
    // Prefetch all arrays used in the time loop asynchronously to the GPU.
    cudaMemLocation gpuLoc = {cudaMemLocationTypeDevice, device};
    gpuCheck(cudaMemPrefetchAsync(A, valBytes, gpuLoc, 0, 0));
    gpuCheck(cudaMemPrefetchAsync(ARowPtr, rowPtrBytes, gpuLoc, 0, 0));
    gpuCheck(cudaMemPrefetchAsync(AColIndx, colIdxBytes, gpuLoc, 0, 0));
    gpuCheck(cudaMemPrefetchAsync(temp, tempBytes, gpuLoc, 0, 0));
    gpuCheck(cudaMemPrefetchAsync(tmp, tempBytes, gpuLoc, 0, 0));
    gpuCheck(cudaDeviceSynchronize());
    cputimer_stop("Prefetching GPU memory to the device");
  }

  // Create the cuBLAS handle
  cublasCheck(cublasCreate(&cublasHandle));
  // Create the cuSPARSE handle
  cusparseCheck(cusparseCreate(&cusparseHandle));
  // Set the cuBLAS pointer mode to host (scalars alpha/beta and the norm are host variables)
  cublasCheck(cublasSetPointerMode(cublasHandle, CUBLAS_POINTER_MODE_HOST));
  // Set the cuSPARSE pointer mode to host (scalars alpha/beta are host variables)
  cusparseCheck(cusparseSetPointerMode(cusparseHandle, CUSPARSE_POINTER_MODE_HOST));

  // Create the CSR matrix descriptor for A (32-bit indices, zero based, FP64)
  cusparseCheck(cusparseCreateCsr(&matA, dimX, dimX, nzv,
                                  ARowPtr, AColIndx, A,
                                  CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                  CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
  // Create the dense vector descriptors for temp (X) and tmp (Y)
  cusparseCheck(cusparseCreateDnVec(&vecX, dimX, temp, CUDA_R_64F));
  cusparseCheck(cusparseCreateDnVec(&vecY, dimX, tmp, CUDA_R_64F));

  // Get the buffer size needed by the generic SpMV routine (tmp = A * temp)
  cusparseCheck(cusparseSpMV_bufferSize(cusparseHandle,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        &one, matA, vecX, &zero, vecY,
                                        CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT,
                                        &bufferSize));
  // Allocate the buffer needed by cuSPARSE
  gpuCheck(cudaMalloc(&buffer, bufferSize > 0 ? bufferSize : 1));

  // Perform the time step iterations, timing each SpMV with CUDA events
  cudaEvent_t spmvStart, spmvStop, loopStart, loopStop;
  gpuCheck(cudaEventCreate(&spmvStart));
  gpuCheck(cudaEventCreate(&spmvStop));
  gpuCheck(cudaEventCreate(&loopStart));
  gpuCheck(cudaEventCreate(&loopStop));
  float spmvTimeMs = 0.f;
  float firstSpmvMs = 0.f;
  int iters = 0;

  gpuCheck(cudaEventRecord(loopStart));
  for (int it = 0; it < nsteps; ++it)
  {
    // tmp = A * temp
    gpuCheck(cudaEventRecord(spmvStart));
    cusparseCheck(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                               &one, matA, vecX, &zero, vecY,
                               CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, buffer));
    gpuCheck(cudaEventRecord(spmvStop));

    // temp = alpha * tmp + temp
    cublasCheck(cublasDaxpy(cublasHandle, dimX, &alpha, tmp, 1, temp, 1));
    // norm = ||tmp|| (this is ||A * temp|| from the SpMV just performed)
    cublasCheck(cublasDnrm2(cublasHandle, dimX, tmp, 1, &norm));

    // Read the SpMV interval. The host pointer-mode Dnrm2 has synchronized the
    // default stream, so spmvStop has completed and the stream is idle here.
    float ms = 0.f;
    gpuCheck(cudaEventElapsedTime(&ms, spmvStart, spmvStop));
    spmvTimeMs += ms;
    if (it == 0)
      firstSpmvMs = ms;
    iters = it + 1;

    // If the norm of A*temp is smaller than 10^-4 exit the loop
    if (norm < 1e-4)
      break;
  }
  gpuCheck(cudaEventRecord(loopStop));
  gpuCheck(cudaEventSynchronize(loopStop));
  float loopMs = 0.f;
  gpuCheck(cudaEventElapsedTime(&loopMs, loopStart, loopStop));

  // Calculate the exact solution below to compute the relative error of the approximation
  thrust::device_ptr<double> thrustPtr(tmp);
  thrust::sequence(thrustPtr, thrustPtr + dimX, tempLeft, (tempRight - tempLeft) / (dimX - 1));

  // The official PDF defines the relative error as ||temp - exact|| / ||exact||,
  // while the template's commented code divides by ||temp||. Compute both.
  // First take ||tmp|| = ||exact|| before overwriting tmp with the error.
  cublasCheck(cublasDnrm2(cublasHandle, dimX, tmp, 1, &norm));
  double exactNorm = norm;

  // tmp = -temp + tmp  (= exact - temp) and ||tmp|| = ||exact - temp||
  one = -1;
  cublasCheck(cublasDaxpy(cublasHandle, dimX, &one, temp, 1, tmp, 1));
  cublasCheck(cublasDnrm2(cublasHandle, dimX, tmp, 1, &norm));
  double absError = norm;

  // ||temp|| (the denominator used by the template's commented code)
  cublasCheck(cublasDnrm2(cublasHandle, dimX, temp, 1, &norm));
  double tempNorm = norm;

  // Official relative error: ||temp - exact|| / ||exact||
  error = absError / exactNorm;
  // Template-comment variant: ||temp - exact|| / ||temp||
  errorTmpl = absError / tempNorm;

  // Performance of one SpMV: nnz multiply-adds = 2*nnz FLOPs.
  // The first SpMV carries lazy-load/setup (and page-fault) cost, so the mean
  // over the remaining iters-1 calls is reported.
  double flopsPerSpmv = 2.0 * nzv;
  double steadySpmvMs = spmvTimeMs - firstSpmvMs;
  double meanSpmvMs = iters > 1 ? steadySpmvMs / (iters - 1) : firstSpmvMs;
  double gflops = meanSpmvMs > 0 ? flopsPerSpmv / (meanSpmvMs * 1e-3) / 1e9 : 0.0;

  printf("Iterations performed: %d (requested %d)\n", iters, nsteps);
  printf("First SpMV: %.4f ms, mean SpMV (excluding first): %.4f ms, SpMV total: %.4f ms, loop: %.4f ms\n",
         firstSpmvMs, meanSpmvMs, spmvTimeMs, loopMs);
  printf("SpMV FLOP per call: %.0f, performance: %.4f GFLOP/s\n", flopsPerSpmv, gflops);
  printf("The relative error of the approximation is %.6e (||temp - exact|| / ||exact||, official)\n", error);
  printf("The relative error with the template's ||temp|| denominator is %.6e (||temp - exact|| / ||temp||)\n", errorTmpl);
  // One machine-readable line for the scripts:
  // RESULT,dimX,nsteps,iters,prefetch,spmv_ms_total,first_spmv_ms,loop_ms,gflops,rel_error,rel_error_tmpl
  printf("RESULT,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6e,%.6e\n",
         dimX, nsteps, iters, prefetchEnabled ? 1 : 0,
         spmvTimeMs, firstSpmvMs, loopMs, gflops, error, errorTmpl);

  gpuCheck(cudaEventDestroy(spmvStart));
  gpuCheck(cudaEventDestroy(spmvStop));
  gpuCheck(cudaEventDestroy(loopStart));
  gpuCheck(cudaEventDestroy(loopStop));

  // Destroy the matrix and dense vector descriptors
  cusparseCheck(cusparseDestroySpMat(matA));
  cusparseCheck(cusparseDestroyDnVec(vecX));
  cusparseCheck(cusparseDestroyDnVec(vecY));

  // Destroy the cuSPARSE handle
  cusparseCheck(cusparseDestroy(cusparseHandle));
  // Destroy the cuBLAS handle
  cublasCheck(cublasDestroy(cublasHandle));

  // Deallocate memory
  gpuCheck(cudaFree(buffer));
  gpuCheck(cudaFree(A));
  gpuCheck(cudaFree(ARowPtr));
  gpuCheck(cudaFree(AColIndx));
  gpuCheck(cudaFree(temp));
  gpuCheck(cudaFree(tmp));

  return 0;
}
