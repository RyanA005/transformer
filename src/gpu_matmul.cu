#include "gpu_matmul.h"

#include <cuda_runtime.h>

#include <limits.h>
#include <stdint.h>
#include <stdio.h>

#define TILE_SIZE 16

static float *device_a;
static float *device_b;
static float *device_c;
static size_t device_a_capacity;
static size_t device_b_capacity;
static size_t device_c_capacity;

__global__ static void matmul_device_kernel(const float *a, const float *b, float *c,
                                            size_t m, size_t k, size_t n,
                                            int transpose_a, int transpose_b,
                                            int accumulate) {
    __shared__ float a_tile[TILE_SIZE][TILE_SIZE];
    __shared__ float b_tile[TILE_SIZE][TILE_SIZE];

    size_t row = (size_t)blockIdx.y * TILE_SIZE + threadIdx.y;
    size_t col = (size_t)blockIdx.x * TILE_SIZE + threadIdx.x;
    float sum = 0.0f;

    size_t tile_count = (k - 1) / TILE_SIZE + 1;
    for (size_t tile = 0; tile < tile_count; tile++) {
        size_t a_col = tile * TILE_SIZE + threadIdx.x;
        size_t b_row = tile * TILE_SIZE + threadIdx.y;

        if (row < m && a_col < k) {
            a_tile[threadIdx.y][threadIdx.x] = transpose_a
                ? a[a_col * m + row]
                : a[row * k + a_col];
        } else {
            a_tile[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (b_row < k && col < n) {
            b_tile[threadIdx.y][threadIdx.x] = transpose_b
                ? b[col * k + b_row]
                : b[b_row * n + col];
        } else {
            b_tile[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        for (size_t i = 0; i < TILE_SIZE; i++)
            sum += a_tile[threadIdx.y][i] * b_tile[i][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < n) {
        if (accumulate)
            c[row * n + col] += sum;
        else
            c[row * n + col] = sum;
    }
}

static int report_cuda_error(const char *operation, cudaError_t error) {
    if (error == cudaSuccess) return 0;
    fprintf(stderr, "%s failed: %s (%s)\n", operation,
            cudaGetErrorName(error), cudaGetErrorString(error));
    return -1;
}

static int ensure_capacity(float **buffer, size_t *capacity, size_t count,
                           const char *operation) {
    if (*capacity >= count) return 0;
    if (count > SIZE_MAX / sizeof(float)) return -1;

    if (*buffer != NULL) {
        cudaError_t error = cudaFree(*buffer);
        *buffer = NULL;
        *capacity = 0;
        if (report_cuda_error("cudaFree", error) != 0) return -1;
    }

    cudaError_t error = cudaMalloc((void **)buffer, count * sizeof(float));
    if (report_cuda_error(operation, error) != 0) return -1;
    *capacity = count;
    return 0;
}

extern "C" int matmul_device(const float *a, const float *b, float *c,
                             size_t m, size_t k, size_t n,
                             enum matmul_operation op_a,
                             enum matmul_operation op_b,
                             int accumulate) {
    if (a == NULL || b == NULL || c == NULL || m == 0 || k == 0 || n == 0)
        return -1;
    if ((op_a != MATMUL_NORMAL && op_a != MATMUL_TRANSPOSE) ||
        (op_b != MATMUL_NORMAL && op_b != MATMUL_TRANSPOSE)) return -1;
    if (m > SIZE_MAX / k || k > SIZE_MAX / n || m > SIZE_MAX / n)
        return -1;

    size_t grid_x = (n - 1) / TILE_SIZE + 1;
    size_t grid_y = (m - 1) / TILE_SIZE + 1;
    if (grid_x > UINT_MAX || grid_y > UINT_MAX) return -1;

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((unsigned int)grid_x, (unsigned int)grid_y);
    matmul_device_kernel<<<grid, block>>>(
        a, b, c, m, k, n,
        op_a == MATMUL_TRANSPOSE, op_b == MATMUL_TRANSPOSE, accumulate != 0);
    if (report_cuda_error("matmul_device_kernel", cudaGetLastError()) != 0)
        return -1;
    return 0;
}

extern "C" int matmul_kernel(const float *a, const float *b, float *c,
                              size_t m, size_t k, size_t n,
                              enum matmul_operation op_a,
                              enum matmul_operation op_b,
                              int accumulate) {
    if (a == NULL || b == NULL || c == NULL || m == 0 || k == 0 || n == 0)
        return -1;

    size_t a_count = m * k;
    size_t b_count = k * n;
    size_t c_count = m * n;
    if (a_count > SIZE_MAX / sizeof(float) ||
        b_count > SIZE_MAX / sizeof(float) ||
        c_count > SIZE_MAX / sizeof(float)) return -1;

    if (ensure_capacity(&device_a, &device_a_capacity, a_count, "cudaMalloc A") != 0 ||
        ensure_capacity(&device_b, &device_b_capacity, b_count, "cudaMalloc B") != 0 ||
        ensure_capacity(&device_c, &device_c_capacity, c_count, "cudaMalloc C") != 0)
        return -1;

    if (report_cuda_error("cudaMemcpy A", cudaMemcpy(
            device_a, a, a_count * sizeof(float), cudaMemcpyHostToDevice)) != 0 ||
        report_cuda_error("cudaMemcpy B", cudaMemcpy(
            device_b, b, b_count * sizeof(float), cudaMemcpyHostToDevice)) != 0)
        return -1;
    if (accumulate && report_cuda_error("cudaMemcpy C", cudaMemcpy(
            device_c, c, c_count * sizeof(float), cudaMemcpyHostToDevice)) != 0)
        return -1;

    if (matmul_device(device_a, device_b, device_c, m, k, n,
                      op_a, op_b, accumulate) != 0) return -1;

    if (report_cuda_error("cudaMemcpy C", cudaMemcpy(
            c, device_c, c_count * sizeof(float), cudaMemcpyDeviceToHost)) != 0)
        return -1;
    return 0;
}

extern "C" void matmul_kernel_shutdown(void) {
    if (device_a != NULL) cudaFree(device_a);
    if (device_b != NULL) cudaFree(device_b);
    if (device_c != NULL) cudaFree(device_c);
    device_a = NULL;
    device_b = NULL;
    device_c = NULL;
    device_a_capacity = 0;
    device_b_capacity = 0;
    device_c_capacity = 0;
}
