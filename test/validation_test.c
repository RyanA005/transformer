#include "dataset.h"
#include "model.h"
#include "train.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void write_tiny_jsonl(const char *path) {
    FILE *f = fopen(path, "w");
    assert(f);
    fputs(
        "{\"c\":\"int add(int a, int b) { return a + b; }\\n\","
        "\"asm\":\"\\tadd\\teax, edi\\n\\tret\\n\"}\n"
        "{\"c\":\"int id(int x) { return x; }\\n\","
        "\"asm\":\"\\tmov\\teax, edi\\n\\tret\\n\"}\n"
        "{\"c\":\"int zero(void) { return 0; }\\n\","
        "\"asm\":\"\\txor\\teax, eax\\n\\tret\\n\"}\n"
        "{\"c\":\"int one(void) { return 1; }\\n\","
        "\"asm\":\"\\tmov\\teax, 1\\n\\tret\\n\"}\n"
        "{\"c\":\"int neg(int x) { return -x; }\\n\","
        "\"asm\":\"\\tneg\\tedi\\n\\tmov\\teax, edi\\n\\tret\\n\"}\n",
        f);
    fclose(f);
}

static void rm_tree(const char *dir) {
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    assert(system(cmd) == 0);
}

int main(void) {
    srand(11);

    char tmp[] = "/tmp/transformer-validation-XXXXXX";
    assert(mkdtemp(tmp) != NULL);

    char jsonl[256], outdir[256], cmd[768];
    assert(snprintf(jsonl, sizeof(jsonl), "%s/tiny.jsonl", tmp) < (int)sizeof(jsonl));
    assert(snprintf(outdir, sizeof(outdir), "%s/out", tmp) < (int)sizeof(outdir));
    write_tiny_jsonl(jsonl);

    assert(snprintf(cmd, sizeof(cmd),
                    "python3 tools/prepare_data.py '%s' -o '%s' --val-ratio 0.4 "
                    "--seed 7 >/dev/null",
                    jsonl, outdir) < (int)sizeof(cmd));
    assert(system(cmd) == 0);

    struct dataset train_ds, val_ds;
    char train_dir[288], val_dir[288];
    assert(snprintf(train_dir, sizeof(train_dir), "%s/train", outdir) < (int)sizeof(train_dir));
    assert(snprintf(val_dir, sizeof(val_dir), "%s/val", outdir) < (int)sizeof(val_dir));
    assert(dataset_load(&train_ds, train_dir) == 0);
    assert(dataset_load(&val_ds, val_dir) == 0);
    assert(train_ds.num_examples + val_ds.num_examples == 5);
    assert(val_ds.num_examples >= 1);
    assert(train_ds.vocab_size == val_ds.vocab_size);

    size_t dim = 16, max_context = 64, num_layers = 1, num_heads = 2;
    struct transformer t;
    assert(model_init(&t, train_ds.vocab_size, dim, max_context, num_layers, num_heads) == 0);

    struct runtime rt;
    assert(runtime_init(&rt, &t) == 0);

    struct grads g;
    assert(grads_init(&g, &t) == 0);

    int *window = malloc(max_context * sizeof(int));
    assert(window);

    /* Prefix window is deterministic. */
    size_t seq_a = 0, seq_b = 0;
    assert(dataset_example_prefix(&val_ds, 0, max_context, window, &seq_a) == 0);
    int *copy = malloc(seq_a * sizeof(int));
    assert(copy);
    memcpy(copy, window, seq_a * sizeof(int));
    assert(dataset_example_prefix(&val_ds, 0, max_context, window, &seq_b) == 0);
    assert(seq_a == seq_b);
    assert(memcmp(copy, window, seq_a * sizeof(int)) == 0);

    float first_train = -1.0f, last_train = -1.0f;
    float first_val = -1.0f, last_val = -1.0f;
    struct adam_state adam;
    assert(adam_init(&adam, &t) == 0);

    const int steps = 50;
    for (int step = 0; step < steps; step++) {
        size_t index = (size_t)(step % (int)train_ds.num_examples);
        size_t seq_len = 0;
        assert(dataset_example_window(&train_ds, index, max_context, window, &seq_len) == 0);

        float loss = train_gradients(&t, &rt, &g, window, seq_len);
        assert(loss >= 0.0f && isfinite(loss));
        adam_step(&t, &adam, &g, 0.005f, 0.01f);

        size_t val_len = 0;
        assert(dataset_example_prefix(&val_ds, 0, max_context, window, &val_len) == 0);
        float vloss = eval_loss(&t, &rt, window, val_len);
        assert(vloss >= 0.0f && isfinite(vloss));

        if (step == 0) {
            first_train = loss;
            first_val = vloss;
        }
        last_train = loss;
        last_val = vloss;
    }
    adam_free(&adam);

    assert(last_train < first_train);

    /* eval_loss must not depend on grads being zeroed afterward. */
    size_t val_len = 0;
    assert(dataset_example_prefix(&val_ds, 0, max_context, window, &val_len) == 0);
    float again = eval_loss(&t, &rt, window, val_len);
    assert(fabsf(again - last_val) < 1e-5f);

    free(copy);
    free(window);
    grads_free(&g);
    runtime_free(&rt);
    model_free(&t);
    dataset_free(&val_ds);
    dataset_free(&train_ds);
    rm_tree(tmp);

    printf("Validation test passed (train %.6f -> %.6f, val %.6f -> %.6f)\n",
           first_train, last_train, first_val, last_val);
    return 0;
}
