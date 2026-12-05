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

static void compare_shape(size_t m, size_t k, size_t n) {
    float *a = malloc(m * k * sizeof(*a));
    float *b = malloc(k * n * sizeof(*b));
    float *cpu = malloc(m * n * sizeof(*cpu));
    float *gpu = malloc(m * n * sizeof(*gpu));
    assert(a != NULL && b != NULL && cpu != NULL && gpu != NULL);

    for (size_t i = 0; i < m * k; i++)
        a[i] = (float)((int)(i % 17) - 8) / 17.0f;
    for (size_t i = 0; i < k * n; i++)
        b[i] = (float)((int)(i % 13) - 6) / 13.0f;

    matmul(a, b, cpu, m, k, n);
    assert(matmul_kernel(a, b, gpu, m, k, n) == 0);
    for (size_t i = 0; i < m * n; i++)
        assert(nearly_equal(cpu[i], gpu[i]));

    free(a);
    free(b);
    free(cpu);
    free(gpu);
}

int main(void) {
    compare_shape(2, 3, 2);
    compare_shape(16, 16, 16);
    compare_shape(17, 19, 23);
    compare_shape(64, 128, 5152);
    compare_shape(4, 5, 3);

    assert(matmul_kernel(NULL, NULL, NULL, 0, 0, 0) != 0);
    matmul_kernel_shutdown();
    puts("GPU matmul test passed");
    return 0;
}
