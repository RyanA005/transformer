#include "dataset.h"
#include "model.h"
#include "train.h"

#undef NDEBUG
#include <assert.h>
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
        "\"asm\":\"\\txor\\teax, eax\\n\\tret\\n\"}\n",
        f);
    fclose(f);
}

static void rm_tree(const char *dir) {
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    assert(system(cmd) == 0);
}

int main(void) {
    srand(7);

    char tmp[] = "/tmp/transformer-pipeline-XXXXXX";
    assert(mkdtemp(tmp) != NULL);

    char jsonl[256], outdir[256], cmd[640];
    assert(snprintf(jsonl, sizeof(jsonl), "%s/tiny.jsonl", tmp) < (int)sizeof(jsonl));
    assert(snprintf(outdir, sizeof(outdir), "%s/out", tmp) < (int)sizeof(outdir));
    write_tiny_jsonl(jsonl);

    assert(snprintf(cmd, sizeof(cmd),
                    "python3 tools/prepare_data.py '%s' -o '%s' >/dev/null",
                    jsonl, outdir) < (int)sizeof(cmd));
    int prep = system(cmd);
    assert(prep == 0);

    struct dataset ds;
    assert(dataset_load(&ds, outdir) == 0);
    assert(ds.num_examples == 3);
    assert(ds.vocab_size > 4);
    assert(ds.token_count >= ds.num_examples * 2);

    size_t dim = 16, max_context = 64, num_layers = 1, num_heads = 2;
    struct transformer t;
    assert(model_init(&t, ds.vocab_size, dim, max_context, num_layers, num_heads) == 0);

    struct runtime rt;
    assert(runtime_init(&rt, &t) == 0);

    struct grads g;
    assert(grads_init(&g, &t) == 0);

    int *window = malloc(max_context * sizeof(int));
    assert(window);

    float first_loss = -1.0f;
    float last_loss = -1.0f;
    const int steps = 40;
    struct adam_state adam;
    assert(adam_init(&adam, &t) == 0);
    for (int step = 0; step < steps; step++) {
        size_t index = (size_t)(step % (int)ds.num_examples);
        size_t seq_len = 0;
        assert(dataset_example_window(&ds, index, max_context, window, &seq_len) == 0);
        assert(seq_len >= 2 && seq_len <= max_context);

        float loss = train_gradients(&t, &rt, &g, window, seq_len);
        assert(loss >= 0.0f);
        adam_step(&t, &adam, &g, 0.005f, 0.01f);
        if (step == 0) first_loss = loss;
        last_loss = loss;
    }
    adam_free(&adam);
    assert(last_loss < first_loss);

    char ckpt[] = "/tmp/transformer-pipeline-XXXXXX.ckpt";
    int fd = mkstemps(ckpt, 5);
    assert(fd >= 0);
    close(fd);
    assert(model_save(&t, ckpt) == 0);

    struct transformer loaded;
    assert(model_load(&loaded, ckpt) == 0);
    assert(loaded.vocab_size == t.vocab_size);
    assert(loaded.dim == t.dim);

    size_t seq_len = 0;
    assert(dataset_example_window(&ds, 0, max_context, window, &seq_len) == 0);
    assert(model_forward(&t, &rt, window, seq_len) == 0);

    struct runtime loaded_rt;
    assert(runtime_init(&loaded_rt, &loaded) == 0);
    assert(model_forward(&loaded, &loaded_rt, window, seq_len) == 0);
    assert(memcmp(rt.probs, loaded_rt.probs, loaded.vocab_size * sizeof(float)) == 0);

    size_t vocab_size = ds.vocab_size;

    unlink(ckpt);
    free(window);
    runtime_free(&loaded_rt);
    model_free(&loaded);
    grads_free(&g);
    runtime_free(&rt);
    model_free(&t);
    dataset_free(&ds);
    rm_tree(tmp);

    printf("Pipeline test passed (loss %.6f -> %.6f, vocab=%zu)\n",
           first_loss, last_loss, vocab_size);
    return 0;
}
