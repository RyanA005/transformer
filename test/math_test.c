#include "helpers.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>

static int nearly_equal(float a, float b, float eps) {
    return fabsf(a - b) <= eps;
}

int main(void) {
    float a[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    float b[4] = {2.0f, 4.0f, 2.0f, 4.0f};
    float c[4];

    matmul(a, b, c, 2, 2, 2);
    assert(nearly_equal(c[0], 2.0f, 1e-6f));
    assert(nearly_equal(c[1], 4.0f, 1e-6f));
    assert(nearly_equal(c[2], 2.0f, 1e-6f));
    assert(nearly_equal(c[3], 4.0f, 1e-6f));

    float z[8] = {1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f, 64.0f, 128.0f};
    float p[8];
    softmax(z, p, 8);

    float sum = 0.0f;
    size_t argmax = 0;
    for (size_t i = 0; i < 8; i++) {
        assert(p[i] >= 0.0f);
        sum += p[i];
        if (p[i] > p[argmax]) argmax = i;
    }
    assert(nearly_equal(sum, 1.0f, 1e-5f));
    assert(argmax == 7);
    assert(nearly_equal(p[7], 1.0f, 1e-5f));

    float mild[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float mild_p[4];
    softmax(mild, mild_p, 4);
    sum = 0.0f;
    for (size_t i = 0; i < 4; i++) {
        assert(mild_p[i] > 0.0f);
        sum += mild_p[i];
    }
    assert(nearly_equal(sum, 1.0f, 1e-5f));
    assert(mild_p[3] > mild_p[2] && mild_p[2] > mild_p[1] && mild_p[1] > mild_p[0]);

    assert(fast_gelu(0.0f) == 0.0f);
    assert(fast_gelu(1.0f) > 0.0f);
    assert(fast_gelu(-1.0f) < 0.0f);

    puts("Math test passed");
    return 0;
}
