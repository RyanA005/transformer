/*
  Runs the same few training steps on the CPU path and the device pipeline,
  starting from identical weights, then compares loss and final weights.

  This is the end-to-end check for every kernel in src/gpu_pipeline.cu:
  if any forward/backward op diverges, the losses and weights drift apart.
*/
#include "gpu_matmul.h"
#include "gpu_pipeline.h"
#include "helpers.h"
#include "model.h"
#include "train.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int nearly_equal(float a, float b) {
    float scale = fmaxf(1.0f, fmaxf(fabsf(a), fabsf(b)));
    return fabsf(a - b) <= 1e-3f * scale;
}

static void random_ids(int *ids, size_t seq_len, size_t vocab) {
    for (size_t i = 0; i < seq_len; i++)
        ids[i] = 1 + (int)(rand01() * (float)(vocab - 1));
}

int main(void) {
    const size_t vocab = 37, dim = 16, ctx = 24, layers = 2, heads = 2;
    const size_t seq_len = 20;
    const float lr = 0.005f, wd = 0.01f;
    // enum, not const ints, so the arrays below aren't VLAs (MSVC has none)
    enum { CTX = 24, STEPS = 3 };
    const int steps = STEPS;

    struct transformer cpu_t, gpu_t;
    srand(1234);
    assert(model_init(&cpu_t, vocab, dim, ctx, layers, heads) == 0);
    srand(1234);
    assert(model_init(&gpu_t, vocab, dim, ctx, layers, heads) == 0);
    assert(memcmp(cpu_t.weights, gpu_t.weights,
                  cpu_t.weight_count * sizeof(float)) == 0);

    // identical token sequence for every step, both paths
    int ids[CTX];
    random_ids(ids, seq_len, vocab);

    // CPU path
    struct runtime cpu_rt;
    struct grads cpu_g;
    struct adam_state cpu_adam;
    assert(runtime_init(&cpu_rt, &cpu_t) == 0);
    assert(grads_init(&cpu_g, &cpu_t) == 0);
    assert(adam_init(&cpu_adam, &cpu_t) == 0);
    float cpu_loss[STEPS];
    memset(cpu_loss, 0, sizeof(cpu_loss));
    for (int s = 0; s < steps; s++) {
        cpu_loss[s] = train_gradients(&cpu_t, &cpu_rt, &cpu_g, ids, seq_len);
        assert(isfinite(cpu_loss[s]) && cpu_loss[s] > 0.0f);
        adam_step(&cpu_t, &cpu_adam, &cpu_g, lr, wd);
    }
    adam_free(&cpu_adam);

    // GPU path (train_gradients/adam_step dispatch to the device pipeline)
    struct runtime gpu_rt = {0};
    struct grads gpu_g = {0};
    struct adam_state gpu_adam;
    assert(gpu_pipeline_init(&gpu_t) == 0);
    assert(adam_init(&gpu_adam, &gpu_t) == 0);
    assert(gpu_adam_init() == 0);
    float gpu_loss[STEPS];
    memset(gpu_loss, 0, sizeof(gpu_loss));
    for (int s = 0; s < steps; s++) {
        gpu_loss[s] = train_gradients(&gpu_t, &gpu_rt, &gpu_g, ids, seq_len);
        assert(isfinite(gpu_loss[s]) && gpu_loss[s] > 0.0f);
        adam_step(&gpu_t, &gpu_adam, &gpu_g, lr, wd);
    }
    adam_free(&gpu_adam);
    assert(gpu_sync_weights(&gpu_t) == 0);

    for (int s = 0; s < steps; s++) {
        printf("step %d loss cpu=%.6f gpu=%.6f\n", s, cpu_loss[s], gpu_loss[s]);
        assert(nearly_equal(cpu_loss[s], gpu_loss[s]));
    }

    size_t mismatches = 0;
    float worst = 0.0f;
    for (size_t i = 0; i < cpu_t.weight_count; i++) {
        float a = cpu_t.weights[i], b = gpu_t.weights[i];
        if (!nearly_equal(a, b)) mismatches++;
        float diff = fabsf(a - b) / fmaxf(1.0f, fmaxf(fabsf(a), fabsf(b)));
        if (diff > worst) worst = diff;
    }
    printf("weights: %zu mismatches, worst relative diff %.2e\n",
           mismatches, worst);
    assert(mismatches == 0);

    gpu_pipeline_shutdown();
    grads_free(&cpu_g);
    grads_free(&gpu_g);
    runtime_free(&cpu_rt);
    runtime_free(&gpu_rt);
    model_free(&cpu_t);
    model_free(&gpu_t);
    puts("GPU train step test passed");
    return 0;
}
