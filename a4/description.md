# Assignment 4

> You as a student are fully responsible for all submitted materials and must be able to defend and explain them without the support of generative AI.

## Submission

- Submit a PDF file fulfilling the following requirements:
  - Named as `HW4_GroupN.pdf`.
  - Include your answers to each question.
  - By submitting the report, all members acknowledge that they understand all answers and can explain them when asked.
- Submit a zip file consisting of the code used in each programming question:
  - Source codes.
  - A simple README with steps to reproduce your answers.

---

## Question 1 - Thread Scheduling and Execution Efficiency

When scheduling threads for parallel execution, each thread block is further partitioned into Warps. Warps are executed in SIMD fashion, i.e., all 32 threads in one warp execute the same instruction but on different data. Divergence occurs when different threads in a warp take different execution paths, e.g., in an if-else construct, some threads take the if-path and the other threads take the else-path. The SIMD hardware would require two passes to cover all paths.

The following CUDA kernel processes a picture of X pixels in the horizontal direction (width) and Y pixels in the vertical direction (height). It doubles the value of each pixel and stores the update value into an output picture. Each thread is in charge of one pixel in the output (if within the range).

```cuda
__global__ void PictureKernel(float* d_Pin, float* d_Pout, int n = X, int m = Y) {
    // Calculate the row # of the d_Pin and d_Pout element to process
    int Row = blockIdx.y * blockDim.y + threadIdx.y;
    // Calculate the column # of the d_Pin and d_Pout element to process
    int Col = blockIdx.x * blockDim.x + threadIdx.x;

    // each thread computes one element of d_Pout
    if ((Row < m) && (Col < n)) {
        d_Pout[Row * n + Col] = 2 * d_Pin[Row * n + Col];
    }
}
```

### Questions to answer in the report

1. Assume X=800 and Y=600, and 2D thread blocks with blockDim = (64, 16), i.e. 64 in X and 16 in Y, are used. How many warps will be generated during the execution of the kernel? How many warps will have control divergence? Please explain your answers.
2. Now assume X=600 and Y=800 instead. How many warps will be generated during the execution of the kernel? How many warps will have control divergence? Please explain your answers.
3. Now assume X=600 and Y=899, how many warps will have control divergence? Please explain your answers.

---

## Question 2 - CUDA Streams

In this exercise, we will reuse the basic 2D Matrix Multiplication program in Assignment 1. For simplicity, assume each matrix A, B, C, has a dimension of `[M, M]`, where M is given by the user. To ease your porting, consider mapping the code regions into four stages: (1) allocate memory in host and device, initialize values (2) data copy (A, B) from CPU and GPU (3) launch the GPU kernel to compute C = A*B (4) data copy (C) from GPU to CPU.

In this exercise, you will start using multiple CUDA Streams in your code to improve its parallelism. It requires changes in steps (2) (3) (4):

- Divide the input matrix A into multiple segments of a given size (S_seg). We start with a simple option that a S_seg consists of N rows. Segments are assigned to the 4 streams in a round-robin fashion.
- Create 4 CUDA streams. Each stream copies one segments in A asynchronously from host to device memory, performs matrix multiplication on an A's segment and the whole B on GPU, writes results into matrix C, and copy C's segments from device memory to host memory asynchronously.
- Add timers to time the end-to-end execution of the complete matrix multiplication. Compare the performance using different segment size: the easiest option is to change the number of rows N.

### Questions to answer in the report

1. Test your multi-stream version using different values for M: 1024, 2048, 4096, 8192. Does your modified code work correctly? Explain how you validate the correctness.
2. Use Nsight system to visualize the timeline and verify whether communication and computation overlap in your implementation. Show the screenshot of the timeline.
3. Present in a bar chart, where x-axis shows the matrix dimension in an increasing order 1024, 2048, 4096, 8192, and 16384, and y-axis reports three bars: the original version using 1 stream, the 4-stream version with a segment size of 4 rows, and the best timing you get from tuning the segment size S_seg. Describe in your own word how segment size impacts on performance based on your tuning?
4. Now change the segment S_seg from N rows to a tile (the dimension of tile is your decision). Change the data movement of B so that each stream does not need to wait for the whole B to be copied to device memory. Repeat steps 1-3. Describe how you pick a suitable tile size.

---

## Bonus - NVIDIA libraries and Unified Memory

Previous exercise implements an explicit finite difference iterative method for the Heat Equation in a one-dimensional metal rod. The program simulates a metal rod with constant heat sources at the boundaries. It models what is happening in the interior of the rod after a long period of time. The heat equation in 1D is given by the differential equation:

$$
\frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2}
$$

where T is time and space varying state of temperature, x is continuous space (distance along the metal rod), and t is continuous time. α is Diffusion coefficient. Using the finite differences method, the heat equation can be discretized into:

$$
T_i^{n+1} = T_i^n + \frac{\alpha \Delta t}{\Delta x^2}\left(T_{i-1}^n - 2T_i^n + T_{i+1}^n\right)
$$

where n is the discrete-time index, and i = 0, 1, ..., dimX - 1, is the temperature value at i-th grid space point with a total of dimX grid points.

Now we change to apply the explicit scheme in matrix form (SpMV) to solve this problem. We consider the Dirichlet boundary condition: the temperature at the two ends is invariant: $T_{\text{left}} = 200$, $T_{\text{right}} = 300$. Given the boundary conditions and the discretization we obtain the algorithm iteratively:

```text
for t from 1 to nsteps:
    tmp = A * temp   (i.e. the 1D temperature vector on the grid)
    temp = alpha * tmp + temp
    norm = vectorNorm(tmp)
    if norm < 1e-4:
        break
end
```

where nsteps is the number of time steps to simulate. The sparse matrix A of `[dimX, dimX]` dimension is given by the tridiagonal matrix:

$$
A = \begin{pmatrix}
0 & 0 & 0 & \cdots & 0 & 0 & 0 \\
1 & -2 & 1 & \cdots & 0 & 0 & 0 \\
0 & 1 & -2 & \cdots & 0 & 0 & 0 \\
\vdots & \vdots & \vdots & \ddots & \vdots & \vdots & \vdots \\
0 & 0 & 0 & \cdots & 1 & -2 & 1 \\
0 & 0 & 0 & \cdots & 0 & 0 & 0
\end{pmatrix}
$$

The first and last rows are zero, and every interior row $i$ ($1 \le i \le \text{dimX} - 2$) has $A_{i,i-1} = 1$, $A_{i,i} = -2$ and $A_{i,i+1} = 1$, so the matrix has $3\,\text{dimX} - 6$ non-zeros.

The relative error is given by:

$$
\text{error} = \frac{\lVert \text{temp} - \text{exact} \rVert}{\lVert \text{exact} \rVert}
$$

where temp is the computed approximation and exact is the exact solution of the problem. The exact solution is already given in the template code `hw4-heat-template.cu`. Your implementation should compare with the exact solution to verify its accuracy. Complete the implementation using CUDA libraries: cuSPARSE and cuBLAS, and Unified Memory.

### Questions to answer in the report

1. Run the program with different dimX values. For each one, explain how you can approximate the FLOPS (floating-point operation per second) achieved in computing the SpMV (sparse matrix multiplication). Report FLOPS achieved by your code at dimX=1024, 2048, 4096, 8192.
2. Based on the Roofline Analysis and Compute workload section from Nsight Compute profiling, what are the main optimization areas to consider?
3. Run the program with dimX=1024 and nsteps = 100, 1000, 5000, 10000, 20000. Plot the relative error of the approximation at different nstep. Explain your observations.
4. Compare the performance with and without the prefetching in Unified Memory. How is the performance impact? Use Nsight profiling framework to get UM related metrics to support the observed performance.
