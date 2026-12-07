/*
  AdamW save/resume: training 2 steps, saving model + optimizer state,
  reloading both into fresh objects and training 1 more step must land on
  the same weights as 3 uninterrupted steps. Also checks that a missing
  .adam file is reported as such and a mismatched one is rejected.

  Built without USE_GPU_MATMUL this covers the CPU path; with it, the same
  check runs on the device pipeline (moments copied off/onto the GPU).
*/
#include "helpers.h"
#include "model.h"
#include "train.h"
#ifdef USE_GPU_MATMUL
#include "gpu_pipeline.h"
#endif

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VOCAB = 23, DIM = 16, CTX = 16, LAYERS = 2, HEADS = 2, SEQ = 12 };
static const float LR = 0.01f, WD = 0.01f;
static const char *CKPT = "adam_resume_test.ckpt";
static const char *ADAM = "adam_resume_test.ckpt.adam";

struct trainer {
    struct transformer t;
    struct runtime rt;
    struct grads g;
    struct adam_state adam;
    int gpu;
};

static void trainer_start(struct trainer *tr, int gpu) {
    tr->gpu = gpu;
    tr->rt = (struct runtime){0};
    tr->g = (struct grads){0};
#ifdef USE_GPU_MATMUL
    if (gpu) {
        assert(gpu_pipeline_init(&tr->t) == 0);
        assert(adam_init(&tr->adam, &tr->t) == 0);
        assert(gpu_adam_init() == 0);
        return;
    }
#endif
    assert(!gpu);
    assert(runtime_init(&tr->rt, &tr->t) == 0);
    assert(grads_init(&tr->g, &tr->t) == 0);
    assert(adam_init(&tr->adam, &tr->t) == 0);
}

static void trainer_steps(struct trainer *tr, const int *ids, int n) {
    for (int s = 0; s < n; s++) {
        float loss = train_gradients(&tr->t, &tr->rt, &tr->g, ids, SEQ);
        assert(isfinite(loss) && loss > 0.0f);
        adam_step(&tr->t, &tr->adam, &tr->g, LR, WD);
    }
#ifdef USE_GPU_MATMUL
    if (tr->gpu) assert(gpu_sync_weights(&tr->t) == 0);
#endif
}

static void trainer_stop(struct trainer *tr) {
#ifdef USE_GPU_MATMUL
    if (tr->gpu) gpu_pipeline_shutdown();
#endif
    adam_free(&tr->adam);
    grads_free(&tr->g);
    runtime_free(&tr->rt);
    model_free(&tr->t);
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

/* the GPU pipeline is a singleton, so each trainer runs and stops in turn */
static void check_resume(int gpu, const int *ids) {
    // reference: 3 uninterrupted steps
    struct trainer ref;
    srand(42);
    assert(model_init(&ref.t, VOCAB, DIM, CTX, LAYERS, HEADS) == 0);
    trainer_start(&ref, gpu);
    trainer_steps(&ref, ids, 3);
    size_t n = ref.t.weight_count;
    float *want = malloc(n * sizeof(float));
    assert(want != NULL);
    memcpy(want, ref.t.weights, n * sizeof(float));
    trainer_stop(&ref);

    // 2 steps, then save model + optimizer state
    struct trainer a;
    srand(42);
    assert(model_init(&a.t, VOCAB, DIM, CTX, LAYERS, HEADS) == 0);
    trainer_start(&a, gpu);
    trainer_steps(&a, ids, 2);
    assert(adam_pull(&a.adam) == 0);
    assert(a.adam.step == 2);
    assert(model_save(&a.t, CKPT) == 0);
    assert(adam_save(&a.adam, a.t.weight_count, 2, ADAM) == 0);
    trainer_stop(&a);

    // fresh process state: load both, train 1 more step
    struct trainer b;
    assert(model_load(&b.t, CKPT) == 0);
    trainer_start(&b, gpu);
    long long done = -1;
    assert(adam_load(&b.adam, b.t.weight_count, &done, ADAM) == 0);
    assert(done == 2 && b.adam.step == 2);
    assert(adam_push(&b.adam) == 0);
    trainer_steps(&b, ids, 1);

    // CPU must match bit for bit; the GPU path is allowed float noise
    float max_diff = max_abs_diff(want, b.t.weights, n);
    trainer_stop(&b);
    printf("%s resume: max |w_ref - w_resumed| = %g\n", gpu ? "gpu" : "cpu", (double)max_diff);
    assert(gpu ? max_diff < 1e-5f : max_diff == 0.0f);

    // without the optimizer state the resumed run would differ
    struct trainer c;
    assert(model_load(&c.t, CKPT) == 0);
    trainer_start(&c, gpu);
    trainer_steps(&c, ids, 1);
    float cold_diff = max_abs_diff(want, c.t.weights, n);
    printf("%s cold restart (moments at zero): max diff = %g\n",
           gpu ? "gpu" : "cpu", (double)cold_diff);
    assert(cold_diff > 1e-4f);
    trainer_stop(&c);
    free(want);
}

int main(void) {
    int ids[SEQ];
    srand(7);
    for (int i = 0; i < SEQ; i++) ids[i] = 1 + rand() % (VOCAB - 1);

    check_resume(0, ids);
#ifdef USE_GPU_MATMUL
    check_resume(1, ids);
#endif

    // missing file -> 1, wrong weight count -> -1
    struct transformer t;
    struct adam_state a;
    assert(model_init(&t, VOCAB, DIM, CTX, LAYERS, HEADS) == 0);
    assert(adam_init(&a, &t) == 0);
    remove(ADAM);
    assert(adam_load(&a, t.weight_count, NULL, ADAM) == 1);
    assert(adam_save(&a, t.weight_count, 0, ADAM) == 0);
    assert(adam_load(&a, t.weight_count + 1, NULL, ADAM) == -1);
    adam_free(&a);
    model_free(&t);

    remove(CKPT);
    remove(ADAM);
    printf("adam resume test passed\n");
    return 0;
}
