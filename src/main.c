#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "model.h"
#include "train.h"

struct train_config {
    const char *data_dir;
    const char *ckpt_path;
    int steps;
    float lr;
    size_t dim;
    size_t max_context;
    size_t num_layers;
    size_t num_heads;
    unsigned seed;
};

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s [--data DIR] [--steps N] [--lr F] [--dim N]\n"
            "          [--context N] [--layers N] [--heads N]\n"
            "          [--ckpt PATH] [--seed N]\n",
            argv0);
}

static int parse_args(int argc, char **argv, struct train_config *cfg) {
    cfg->data_dir = "data";
    cfg->ckpt_path = "model.ckpt";
    cfg->steps = 100;
    cfg->lr = 3e-3f;
    cfg->dim = 64;
    cfg->max_context = 256;
    cfg->num_layers = 2;
    cfg->num_heads = 4;
    cfg->seed = 1337;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(arg, "--data") == 0 && val) {
            cfg->data_dir = val; i++;
        } else if (strcmp(arg, "--ckpt") == 0 && val) {
            cfg->ckpt_path = val; i++;
        } else if (strcmp(arg, "--steps") == 0 && val) {
            cfg->steps = atoi(val); i++;
        } else if (strcmp(arg, "--lr") == 0 && val) {
            cfg->lr = strtof(val, NULL); i++;
        } else if (strcmp(arg, "--dim") == 0 && val) {
            cfg->dim = (size_t)atoi(val); i++;
        } else if (strcmp(arg, "--context") == 0 && val) {
            cfg->max_context = (size_t)atoi(val); i++;
        } else if (strcmp(arg, "--layers") == 0 && val) {
            cfg->num_layers = (size_t)atoi(val); i++;
        } else if (strcmp(arg, "--heads") == 0 && val) {
            cfg->num_heads = (size_t)atoi(val); i++;
        } else if (strcmp(arg, "--seed") == 0 && val) {
            cfg->seed = (unsigned)atoi(val); i++;
        } else if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            usage(argv[0]);
            return 1;
        } else {
            fprintf(stderr, "unknown arg: %s\n", arg);
            usage(argv[0]);
            return -1;
        }
    }

    if (cfg->steps < 1 || cfg->lr <= 0.0f || cfg->dim == 0 ||
        cfg->max_context < 2 || cfg->num_layers == 0 || cfg->num_heads == 0 ||
        cfg->dim % cfg->num_heads != 0) {
        fprintf(stderr, "invalid training config\n");
        return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    struct train_config cfg;
    int pargc = parse_args(argc, argv, &cfg);
    if (pargc != 0) return pargc < 0 ? 1 : 0;

    srand(cfg.seed);

    struct dataset ds;
    if (dataset_load(&ds, cfg.data_dir) != 0) {
        fprintf(stderr, "failed to load dataset from %s\n", cfg.data_dir);
        return 1;
    }
    printf("loaded %zu examples, %zu tokens, vocab_size=%zu\n",
           ds.num_examples, ds.token_count, ds.vocab_size);

    struct transformer t;
    if (model_init(&t, ds.vocab_size, cfg.dim, cfg.max_context,
                   cfg.num_layers, cfg.num_heads) != 0) {
        fprintf(stderr, "model_init failed\n");
        dataset_free(&ds);
        return 1;
    }

    struct runtime rt;
    if (runtime_init(&rt, &t) != 0) {
        fprintf(stderr, "runtime_init failed\n");
        model_free(&t);
        dataset_free(&ds);
        return 1;
    }

    struct grads g;
    if (grads_init(&g, &t) != 0) {
        fprintf(stderr, "grads_init failed\n");
        runtime_free(&rt);
        model_free(&t);
        dataset_free(&ds);
        return 1;
    }

    int *window = malloc(cfg.max_context * sizeof(int));
    if (window == NULL) {
        fprintf(stderr, "window alloc failed\n");
        grads_free(&g);
        runtime_free(&rt);
        model_free(&t);
        dataset_free(&ds);
        return 1;
    }

    printf("training steps=%d lr=%g dim=%zu context=%zu layers=%zu heads=%zu\n",
           cfg.steps, (double)cfg.lr, cfg.dim, cfg.max_context,
           cfg.num_layers, cfg.num_heads);

    float first_loss = -1.0f;
    float last_loss = -1.0f;
    for (int step = 0; step < cfg.steps; step++) {
        size_t index = (size_t)(rand() % (int)ds.num_examples);
        size_t seq_len = 0;
        if (dataset_example_window(&ds, index, cfg.max_context, window, &seq_len) != 0) {
            fprintf(stderr, "failed to sample example %zu\n", index);
            free(window);
            grads_free(&g);
            runtime_free(&rt);
            model_free(&t);
            dataset_free(&ds);
            return 1;
        }

        float loss = train_step(&t, &rt, &g, window, seq_len, cfg.lr);
        if (loss < 0.0f) {
            fprintf(stderr, "train_step failed at step %d\n", step);
            free(window);
            grads_free(&g);
            runtime_free(&rt);
            model_free(&t);
            dataset_free(&ds);
            return 1;
        }

        if (step == 0) first_loss = loss;
        last_loss = loss;
        if (step % 10 == 0 || step == cfg.steps - 1) {
            printf("step %5d  loss=%.6f  seq_len=%zu  example=%zu\n",
                   step, loss, seq_len, index);
        }
    }

    if (model_save(&t, cfg.ckpt_path) != 0) {
        fprintf(stderr, "model_save failed: %s\n", cfg.ckpt_path);
        free(window);
        grads_free(&g);
        runtime_free(&rt);
        model_free(&t);
        dataset_free(&ds);
        return 1;
    }

    printf("loss %.6f -> %.6f\n", first_loss, last_loss);
    printf("saved checkpoint to %s\n", cfg.ckpt_path);

    free(window);
    grads_free(&g);
    runtime_free(&rt);
    model_free(&t);
    dataset_free(&ds);
    return 0;
}
