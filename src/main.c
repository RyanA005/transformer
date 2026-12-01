#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "model.h"
#include "train.h"

struct train_config {
    const char *data_dir;
    const char *ckpt_path;
    const char *log_path;
    int steps;
    int save_every;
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
            "          [--ckpt PATH] [--save-every N] [--log PATH]\n"
            "          [--seed N]\n",
            argv0);
}

static int parse_args(int argc, char **argv, struct train_config *cfg) {
    cfg->data_dir = "data";
    cfg->ckpt_path = "model.ckpt";
    cfg->log_path = "data/train_loss.csv";
    cfg->steps = 20000;
    cfg->save_every = 1000;
    cfg->lr = 1e-3f;
    cfg->dim = 128;
    cfg->max_context = 512;
    cfg->num_layers = 4;
    cfg->num_heads = 4;
    cfg->seed = 1337;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(arg, "--data") == 0 && val) {
            cfg->data_dir = val; i++;
        } else if (strcmp(arg, "--ckpt") == 0 && val) {
            cfg->ckpt_path = val; i++;
        } else if (strcmp(arg, "--log") == 0 && val) {
            cfg->log_path = val; i++;
        } else if (strcmp(arg, "--steps") == 0 && val) {
            cfg->steps = atoi(val); i++;
        } else if (strcmp(arg, "--save-every") == 0 && val) {
            cfg->save_every = atoi(val); i++;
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
        cfg->dim % cfg->num_heads != 0 || cfg->save_every < 0) {
        fprintf(stderr, "invalid training config\n");
        return -1;
    }
    return 0;
}

static void cleanup(int *window, struct grads *g, struct runtime *rt,
                    struct transformer *t, struct dataset *ds, FILE *logf) {
    if (logf) fclose(logf);
    free(window);
    if (g) grads_free(g);
    if (rt) runtime_free(rt);
    if (t) model_free(t);
    if (ds) dataset_free(ds);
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
    fflush(stdout);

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
        cleanup(NULL, &g, &rt, &t, &ds, NULL);
        return 1;
    }

    FILE *logf = NULL;
    if (cfg.log_path != NULL && cfg.log_path[0] != '\0') {
        logf = fopen(cfg.log_path, "w");
        if (logf == NULL) {
            fprintf(stderr, "failed to open log: %s\n", cfg.log_path);
            cleanup(window, &g, &rt, &t, &ds, NULL);
            return 1;
        }
        fprintf(logf, "step,loss,seq_len,example\n");
        fflush(logf);
    }

    printf("training steps=%d lr=%g dim=%zu context=%zu layers=%zu heads=%zu "
           "save_every=%d ckpt=%s log=%s\n",
           cfg.steps, (double)cfg.lr, cfg.dim, cfg.max_context,
           cfg.num_layers, cfg.num_heads, cfg.save_every, cfg.ckpt_path,
           cfg.log_path ? cfg.log_path : "(none)");
    fflush(stdout);

    float first_loss = -1.0f;
    float last_loss = -1.0f;
    for (int step = 0; step < cfg.steps; step++) {
        size_t index = (size_t)(rand() % (int)ds.num_examples);
        size_t seq_len = 0;
        if (dataset_example_window(&ds, index, cfg.max_context, window, &seq_len) != 0) {
            fprintf(stderr, "failed to sample example %zu\n", index);
            cleanup(window, &g, &rt, &t, &ds, logf);
            return 1;
        }

        float loss = train_step(&t, &rt, &g, window, seq_len, cfg.lr);
        if (loss < 0.0f) {
            fprintf(stderr, "train_step failed at step %d\n", step);
            cleanup(window, &g, &rt, &t, &ds, logf);
            return 1;
        }

        if (step == 0) first_loss = loss;
        last_loss = loss;

        if (logf != NULL) {
            fprintf(logf, "%d,%.6f,%zu,%zu\n", step, loss, seq_len, index);
            if (step % 10 == 0) fflush(logf);
        }

        if (step % 10 == 0 || step == cfg.steps - 1) {
            printf("step %5d  loss=%.6f  seq_len=%zu  example=%zu\n",
                   step, loss, seq_len, index);
            fflush(stdout);
        }

        int should_save = 0;
        if (cfg.save_every > 0 && step > 0 && (step + 1) % cfg.save_every == 0)
            should_save = 1;
        if (step == cfg.steps - 1)
            should_save = 1;

        if (should_save) {
            if (model_save(&t, cfg.ckpt_path) != 0) {
                fprintf(stderr, "model_save failed at step %d: %s\n",
                        step, cfg.ckpt_path);
                cleanup(window, &g, &rt, &t, &ds, logf);
                return 1;
            }
            printf("saved checkpoint to %s after %d steps\n",
                   cfg.ckpt_path, step + 1);
            fflush(stdout);
            if (logf != NULL) fflush(logf);
        }
    }

    printf("loss %.6f -> %.6f\n", first_loss, last_loss);
    fflush(stdout);

    cleanup(window, &g, &rt, &t, &ds, logf);
    return 0;
}
