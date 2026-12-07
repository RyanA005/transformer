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
    setvbuf(stdout, NULL, _IONBF, 0); /* prints survive assert aborts */
    const size_t vocab = 37, dim = 16, ctx = 24, layers = 2, heads = 2;
    const size_t seq_len = 20;
    const float lr = 0.05f;
    const int steps = 3;

    struct transformer cpu_t, gpu_t;
    srand(1234);
    assert(model_init(&cpu_t, vocab, dim, ctx, layers, heads) == 0);
    srand(1234);
    assert(model_init(&gpu_t, vocab, dim, ctx, layers, heads) == 0);
    assert(memcmp(cpu_t.weights, gpu_t.weights,
                  cpu_t.weight_count * sizeof(float)) == 0);

    // identical token sequence for every step, both paths
    int ids[ctx];
    random_ids(ids, seq_len, vocab);

    // CPU path
    struct runtime cpu_rt;
    struct grads cpu_g;
    assert(runtime_init(&cpu_rt, &cpu_t) == 0);
    assert(grads_init(&cpu_g, &cpu_t) == 0);
    float cpu_loss[steps];
    memset(cpu_loss, 0, sizeof(cpu_loss));
    for (int s = 0; s < steps; s++) {
        cpu_loss[s] = train_gradients(&cpu_t, &cpu_rt, &cpu_g, ids, seq_len);
        assert(isfinite(cpu_loss[s]) && cpu_loss[s] > 0.0f);
        sgd_step(&cpu_t, &cpu_g, lr);
    }

    // GPU path (train_gradients/sgd_step dispatch to the device pipeline)
    struct runtime gpu_rt = {0};
    struct grads gpu_g = {0};
    assert(gpu_pipeline_init(&gpu_t) == 0);
    float gpu_loss[steps];
    memset(gpu_loss, 0, sizeof(gpu_loss));
    for (int s = 0; s < steps; s++) {
        gpu_loss[s] = train_gradients(&gpu_t, &gpu_rt, &gpu_g, ids, seq_len);
        assert(isfinite(gpu_loss[s]) && gpu_loss[s] > 0.0f);
        sgd_step(&gpu_t, &gpu_g, lr);
    }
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

    grads_free(&cpu_g);
    runtime_free(&cpu_rt);
    model_free(&cpu_t);
    model_free(&gpu_t);
    gpu_pipeline_shutdown();

    /*
      Batch-of-2 parity: zero once, accumulate two examples, scale to a mean,
      then update. Exercises zero_grads / train_accumulate / scale_grads.
    */
    srand(4321);
    assert(model_init(&cpu_t, vocab, dim, ctx, layers, heads) == 0);
    srand(4321);
    assert(model_init(&gpu_t, vocab, dim, ctx, layers, heads) == 0);
    assert(memcmp(cpu_t.weights, gpu_t.weights,
                  cpu_t.weight_count * sizeof(float)) == 0);

    int batch_ids[2][ctx];
    random_ids(batch_ids[0], seq_len, vocab);
    random_ids(batch_ids[1], seq_len, vocab);

    /*
      CPU side first: the GPU pipeline must NOT be active yet, or these
      calls would dispatch to the device.
    */
    float cpu_batch_loss = 0.0f;
    assert(runtime_init(&cpu_rt, &cpu_t) == 0);
    assert(grads_init(&cpu_g, &cpu_t) == 0);
    zero_grads(&cpu_t, &cpu_g);
    for (size_t b = 0; b < 2; b++) {
        float l = train_accumulate(&cpu_t, &cpu_rt, &cpu_g, batch_ids[b], seq_len);
        assert(isfinite(l) && l > 0.0f);
        cpu_batch_loss += l;
    }
    scale_grads(&cpu_t, &cpu_g, 0.5f);
    sgd_step(&cpu_t, &cpu_g, lr);

    // GPU side: the same batch through the device dispatch
    float gpu_batch_loss = 0.0f;
    assert(runtime_init(&gpu_rt, &gpu_t) == 0);
    assert(grads_init(&gpu_g, &gpu_t) == 0);
    assert(gpu_pipeline_init(&gpu_t) == 0);
    zero_grads(&gpu_t, &gpu_g);
    for (size_t b = 0; b < 2; b++) {
        float l = train_accumulate(&gpu_t, &gpu_rt, &gpu_g, batch_ids[b], seq_len);
        assert(isfinite(l) && l > 0.0f);
        gpu_batch_loss += l;
    }
    scale_grads(&gpu_t, &gpu_g, 0.5f);
    sgd_step(&gpu_t, &gpu_g, lr);
    assert(gpu_sync_weights(&gpu_t) == 0);

    /* compare the summed gradients before they hit the optimizer */
    assert(gpu_sync_grads(&gpu_g) == 0);
    {
        size_t gmis = 0;
        float gworst = 0.0f;
        size_t shown = 0;
        for (size_t i = 0; i < cpu_g.tensors.weight_count; i++) {
            float a = cpu_g.tensors.weights[i], b = gpu_g.tensors.weights[i];
            if (!nearly_equal(a, b)) {
                gmis++;
                if (shown < 12) {
                    printf("grad[%zu] cpu=%.6f gpu=%.6f\n", i, a, b);
                    shown++;
                }
            }
            float diff = fabsf(a - b) / fmaxf(1.0f, fmaxf(fabsf(a), fabsf(b)));
            if (diff > gworst) gworst = diff;
        }
        printf("grads: %zu mismatches, worst %.2e\n", gmis, gworst);
    }

    printf("batch loss cpu=%.6f gpu=%.6f\n",
           cpu_batch_loss / 2.0f, gpu_batch_loss / 2.0f);
    assert(nearly_equal(cpu_batch_loss / 2.0f, gpu_batch_loss / 2.0f));
    mismatches = 0;
    worst = 0.0f;
    {
        struct region { const char *name; size_t start, end; };
        size_t layer_stride = 4 * dim * dim + 4 * dim + dim * 4 * dim + 4 * dim * dim;
        size_t layer_base = (2 * vocab + ctx) * dim;
        struct region regions[] = {
            {"token_emb", 0, vocab * dim},
            {"pos_emb", vocab * dim, (vocab + ctx) * dim},
            {"unembed", (vocab + ctx) * dim, (2 * vocab + ctx) * dim},
            {"layer0", layer_base, layer_base + layer_stride},
            {"layer1", layer_base + layer_stride, layer_base + 2 * layer_stride},
            {"final_norm", layer_base + 2 * layer_stride, cpu_t.weight_count},
        };
        for (size_t r = 0; r < 6; r++) {
            size_t count = 0;
            float rworst = 0.0f;
            for (size_t i = regions[r].start; i < regions[r].end; i++) {
                float a = cpu_t.weights[i], b = gpu_t.weights[i];
                if (!nearly_equal(a, b)) count++;
                float diff = fabsf(a - b) / fmaxf(1.0f, fmaxf(fabsf(a), fabsf(b)));
                if (diff > rworst) rworst = diff;
            }
            printf("%-10s %zu mismatches, worst %.2e\n",
                   regions[r].name, count, rworst);
            mismatches += count;
            if (rworst > worst) worst = rworst;
        }
    }
    printf("batch weights: %zu mismatches, worst relative diff %.2e\n",
           mismatches, worst);
    assert(mismatches == 0);

    grads_free(&cpu_g);
    runtime_free(&cpu_rt);
    model_free(&cpu_t);
    model_free(&gpu_t);
    gpu_pipeline_shutdown();

    /*
      Adam + clip parity: two single-example updates with the full
      zero -> accumulate -> clip -> adam_step sequence, batch 1.
      CPU side first: the device pipeline must not be active yet.
    */
    srand(9876);
    assert(model_init(&cpu_t, vocab, dim, ctx, layers, heads) == 0);
    srand(9876);
    assert(model_init(&gpu_t, vocab, dim, ctx, layers, heads) == 0);
    assert(memcmp(cpu_t.weights, gpu_t.weights,
                  cpu_t.weight_count * sizeof(float)) == 0);

    int adam_ids[ctx];
    random_ids(adam_ids, seq_len, vocab);

    struct adam_state cpu_adam, gpu_adam;
    float cpu_adam_loss = 0.0f, gpu_adam_loss = 0.0f;
    assert(adam_init(&cpu_adam, &cpu_t) == 0);
    assert(runtime_init(&cpu_rt, &cpu_t) == 0);
    assert(grads_init(&cpu_g, &cpu_t) == 0);
    for (int s = 0; s < 2; s++) {
        zero_grads(&cpu_t, &cpu_g);
        cpu_adam_loss = train_accumulate(&cpu_t, &cpu_rt, &cpu_g, adam_ids, seq_len);
        clip_grads(&cpu_t, &cpu_g, 1.0f);
        adam_step(&cpu_t, &cpu_adam, &cpu_g, 3e-4f);
    }

    assert(adam_init(&gpu_adam, &gpu_t) == 0);
    assert(runtime_init(&gpu_rt, &gpu_t) == 0);
    assert(grads_init(&gpu_g, &gpu_t) == 0);
    assert(gpu_pipeline_init(&gpu_t) == 0);
    assert(gpu_adam_init() == 0);
    for (int s = 0; s < 2; s++) {
        zero_grads(&gpu_t, &gpu_g);
        gpu_adam_loss = train_accumulate(&gpu_t, &gpu_rt, &gpu_g, adam_ids, seq_len);
        clip_grads(&gpu_t, &gpu_g, 1.0f);
        adam_step(&gpu_t, &gpu_adam, &gpu_g, 3e-4f);
    }
    assert(gpu_sync_weights(&gpu_t) == 0);

    printf("adam loss cpu=%.6f gpu=%.6f\n", cpu_adam_loss, gpu_adam_loss);
    assert(nearly_equal(cpu_adam_loss, gpu_adam_loss));
    mismatches = 0;
    worst = 0.0f;
    for (size_t i = 0; i < cpu_t.weight_count; i++) {
        float a = cpu_t.weights[i], b = gpu_t.weights[i];
        if (!nearly_equal(a, b)) mismatches++;
        float diff = fabsf(a - b) / fmaxf(1.0f, fmaxf(fabsf(a), fabsf(b)));
        if (diff > worst) worst = diff;
    }
    printf("adam weights: %zu mismatches, worst relative diff %.2e\n",
           mismatches, worst);
    assert(mismatches == 0);

    adam_free(&cpu_adam);
    adam_free(&gpu_adam);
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
