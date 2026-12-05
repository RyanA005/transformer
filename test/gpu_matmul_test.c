#include "gpu_matmul.h"
#include "helpers.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int nearly_equal(float a, float b) {
    float scale = fmaxf(1.0f, fmaxf(fabsf(a), fabsf(b)));
    return fabsf(a - b) <= 1e-4f * scale;
}

static float matrix_value(const float *matrix, size_t row, size_t col,
                          size_t rows, size_t cols,
                          enum matmul_operation operation) {
    if (operation == MATMUL_TRANSPOSE)
        return matrix[col * rows + row];
    return matrix[row * cols + col];
}

static void compare_shape(size_t m, size_t k, size_t n,
                          enum matmul_operation op_a,
                          enum matmul_operation op_b,
                          int accumulate) {
    float *a = malloc(m * k * sizeof(*a));
    float *b = malloc(k * n * sizeof(*b));
    float *cpu = malloc(m * n * sizeof(*cpu));
    float *gpu = malloc(m * n * sizeof(*gpu));
    assert(a != NULL && b != NULL && cpu != NULL && gpu != NULL);

    for (size_t i = 0; i < m * k; i++)
        a[i] = (float)((int)(i % 17) - 8) / 17.0f;
    for (size_t i = 0; i < k * n; i++)
        b[i] = (float)((int)(i % 13) - 6) / 13.0f;

    for (size_t i = 0; i < m * n; i++) {
        cpu[i] = accumulate ? 0.25f : 0.0f;
        gpu[i] = cpu[i];
    }
    for (size_t row = 0; row < m; row++) {
        for (size_t col = 0; col < n; col++) {
            for (size_t inner = 0; inner < k; inner++) {
                cpu[row * n + col] +=
                    matrix_value(a, row, inner, m, k, op_a) *
                    matrix_value(b, inner, col, k, n, op_b);
            }
        }
    }

    assert(matmul_kernel(a, b, gpu, m, k, n,
                         op_a, op_b, accumulate) == 0);
    for (size_t i = 0; i < m * n; i++)
        assert(nearly_equal(cpu[i], gpu[i]));

    free(a);
    free(b);
    free(cpu);
    free(gpu);
}

int main(void) {
    compare_shape(2, 3, 2, MATMUL_NORMAL, MATMUL_NORMAL, 0);
    compare_shape(16, 16, 16, MATMUL_NORMAL, MATMUL_NORMAL, 0);
    compare_shape(17, 19, 23, MATMUL_NORMAL, MATMUL_NORMAL, 0);
    compare_shape(64, 128, 5152, MATMUL_NORMAL, MATMUL_NORMAL, 0);
    compare_shape(4, 5, 3, MATMUL_NORMAL, MATMUL_TRANSPOSE, 0);
    compare_shape(4, 5, 3, MATMUL_TRANSPOSE, MATMUL_NORMAL, 0);
    compare_shape(4, 5, 3, MATMUL_TRANSPOSE, MATMUL_TRANSPOSE, 0);
    compare_shape(17, 19, 23, MATMUL_NORMAL, MATMUL_NORMAL, 1);

    assert(matmul_kernel(NULL, NULL, NULL, 0, 0, 0,
                         MATMUL_NORMAL, MATMUL_NORMAL, 0) != 0);
    matmul_kernel_shutdown();
    puts("GPU matmul test passed");
    return 0;
}
