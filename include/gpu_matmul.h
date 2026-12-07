#ifndef GPU_MATMUL_H
#define GPU_MATMUL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum matmul_operation {
    MATMUL_NORMAL,
    MATMUL_TRANSPOSE
};

int matmul_kernel(const float *a, const float *b, float *c,
                  size_t m, size_t k, size_t n,
                  enum matmul_operation op_a,
                  enum matmul_operation op_b,
                  int accumulate);

/*
  Same matmul but every pointer is already a device address.
  Weights and activations can stay resident on the GPU between calls.
*/
int matmul_device(const float *a, const float *b, float *c,
                  size_t m, size_t k, size_t n,
                  enum matmul_operation op_a,
                  enum matmul_operation op_b,
                  int accumulate);
void matmul_kernel_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif
