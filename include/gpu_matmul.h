#ifndef GPU_MATMUL_H
#define GPU_MATMUL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int matmul_kernel(const float *a, const float *b, float *c,
                  size_t m, size_t k, size_t n);
void matmul_kernel_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif
