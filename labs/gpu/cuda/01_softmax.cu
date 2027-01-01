// [GPU] CUDA C++ row-wise softmax kernel (one block per row, block reduction).
// Build & run on a GPU machine (Colab / AutoDL / Kaggle with nvcc):
//   nvcc -O2 -o softmax 01_softmax.cu && ./softmax

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>

__global__ void softmax_rows(const float* __restrict__ x, float* __restrict__ y,
                             int rows, int cols) {
    extern __shared__ float buf[];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)row * cols;
    float* yr = y + (size_t)row * cols;

    // 1) row max (parallel reduction)
    float local_max = -FLT_MAX;
    for (int c = tid; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, xr[c]);
    }
    buf[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            buf[tid] = fmaxf(buf[tid], buf[tid + s]);
        }
        __syncthreads();
    }
    const float row_max = buf[0];

    // 2) row sum of exp(x - max)
    float local_sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        local_sum += expf(xr[c] - row_max);
    }
    buf[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            buf[tid] += buf[tid + s];
        }
        __syncthreads();
    }
    const float row_sum = buf[0];

    // 3) normalise
    for (int c = tid; c < cols; c += blockDim.x) {
        yr[c] = expf(xr[c] - row_max) / row_sum;
    }
}

int main() {
    const int rows = 64;
    const int cols = 1024;
    const int threads = 256;
    const size_t bytes = (size_t)rows * cols * sizeof(float);

    float *d_x = nullptr, *d_y = nullptr;
    cudaMalloc(&d_x, bytes);
    cudaMalloc(&d_y, bytes);

    float* h_x = (float*)malloc(bytes);
    float* h_y = (float*)malloc(bytes);
    if (!h_x || !h_y) {
        printf("host alloc failed\n");
        return 1;
    }
    srand(0);
    for (int i = 0; i < rows * cols; i++) {
        h_x[i] = ((float)rand() / (float)RAND_MAX) * 4.0f - 2.0f;
    }
    cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice);

    softmax_rows<<<rows, threads, threads * sizeof(float)>>>(d_x, d_y, rows, cols);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int r = 0; r < rows; r++) {
        double sum = 0.0;
        for (int c = 0; c < cols; c++) {
            sum += h_y[(size_t)r * cols + c];
        }
        if (fabs(sum - 1.0) > 1e-4) {
            bad++;
        }
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    const int iters = 50;
    cudaEventRecord(start);
    for (int i = 0; i < iters; i++) {
        softmax_rows<<<rows, threads, threads * sizeof(float)>>>(d_x, d_y, rows, cols);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    printf("[cuda-softmax] rows=%d cols=%d sum_check_bad=%d avg_ms=%.4f\n", rows, cols, bad,
           ms / (float)iters);

    cudaFree(d_x);
    cudaFree(d_y);
    free(h_x);
    free(h_y);
    return bad == 0 ? 0 : 1;
}
