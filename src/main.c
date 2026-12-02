#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "hashmap.h"
#include "model.h"
#include "tokenizer.h"
#include "train.h"

struct app_config {
    const char *data_dir;
    const char *ckpt_path;
    const char *log_path;
    const char *resume_path;
    const char *prompt;
    int steps;
    int start_step;
    int save_every;
    int max_new_tokens;
    int generate;
    int seed_preamble; /* default on: inject universal asm header after <asm> */
    float lr;
    size_t dim;
    size_t max_context;
    size_t num_layers;
    size_t num_heads;
    unsigned seed;
};

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage:\n"
            "  train:  %s [--data DIR] [--steps N] [--start-step N] [--resume CKPT]\n"
            "          [--lr F] [--dim N] [--context N] [--layers N] [--heads N]\n"
            "          [--ckpt PATH] [--save-every N] [--log PATH] [--seed N]\n"
            "  infer:  %s --generate [--ckpt PATH] [--data DIR] [--prompt TEXT]\n"
            "          [--max-new N] [--no-preamble]\n",
            argv0, argv0);
}

static int parse_args(int argc, char **argv, struct app_config *cfg) {
    cfg->data_dir = "data";
    cfg->ckpt_path = "model.ckpt";
    cfg->log_path = "data/train_loss.csv";
    cfg->resume_path = NULL;
    cfg->prompt = "int add(int a, int b) {\n    return a + b;\n}\n";
    cfg->steps = 20000;
    cfg->start_step = 0;
    cfg->save_every = 1000;
    cfg->max_new_tokens = 128;
    cfg->generate = 0;
    cfg->seed_preamble = 1;
    cfg->lr = 1e-3f;
    cfg->dim = 128;
    cfg->max_context = 512;
    cfg->num_layers = 4;
    cfg->num_heads = 4;
    cfg->seed = 1337;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(arg, "--generate") == 0) {
            cfg->generate = 1;
        } else if (strcmp(arg, "--no-preamble") == 0) {
            cfg->seed_preamble = 0;
        } else if (strcmp(arg, "--data") == 0 && val) {
            cfg->data_dir = val; i++;
        } else if (strcmp(arg, "--ckpt") == 0 && val) {
            cfg->ckpt_path = val; i++;
        } else if (strcmp(arg, "--resume") == 0 && val) {
            cfg->resume_path = val; i++;
        } else if (strcmp(arg, "--log") == 0 && val) {
            cfg->log_path = val; i++;
        } else if (strcmp(arg, "--prompt") == 0 && val) {
            cfg->prompt = val; i++;
        } else if (strcmp(arg, "--steps") == 0 && val) {
            cfg->steps = atoi(val); i++;
        } else if (strcmp(arg, "--start-step") == 0 && val) {
            cfg->start_step = atoi(val); i++;
        } else if (strcmp(arg, "--save-every") == 0 && val) {
            cfg->save_every = atoi(val); i++;
        } else if (strcmp(arg, "--max-new") == 0 && val) {
            cfg->max_new_tokens = atoi(val); i++;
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

    if (cfg->generate) {
        if (cfg->max_new_tokens < 1) {
            fprintf(stderr, "invalid --max-new\n");
            return -1;
        }
        return 0;
    }

    if (cfg->steps < 1 || cfg->start_step < 0 || cfg->lr <= 0.0f ||
        cfg->save_every < 0) {
        fprintf(stderr, "invalid training config\n");
        return -1;
    }
    if (cfg->resume_path == NULL) {
        if (cfg->dim == 0 || cfg->max_context < 2 || cfg->num_layers == 0 ||
            cfg->num_heads == 0 || cfg->dim % cfg->num_heads != 0) {
            fprintf(stderr, "invalid model shape\n");
            return -1;
        }
    }
    return 0;
}

static char *path_join(const char *dir, const char *name) {
    size_t n = strlen(dir) + 1 + strlen(name) + 1;
    char *path = malloc(n);
    if (!path) return NULL;
    snprintf(path, n, "%s/%s", dir, name);
    return path;
}

static size_t argmax_f(const float *p, size_t n) {
    size_t best = 0;
    for (size_t i = 1; i < n; i++)
        if (p[i] > p[best]) best = i;
    return best;
}

/* Block continuing an exact k-token loop (common failure: \\t.L2\\n repeating). */
static size_t pick_next_token(float *probs, size_t vocab_size,
                              const int *ids, size_t seq_len) {
    if (seq_len >= 2 && ids[seq_len - 1] == ids[seq_len - 2])
        probs[ids[seq_len - 1]] = -1e30f;

    for (size_t k = 2; k <= 8 && 2 * k <= seq_len; k++) {
        int loop = 1;
        for (size_t i = 0; i < k; i++) {
            if (ids[seq_len - k + i] != ids[seq_len - 2 * k + i]) {
                loop = 0;
                break;
            }
        }
        if (loop)
            probs[ids[seq_len - k]] = -1e30f;
    }
    return argmax_f(probs, vocab_size);
}

static int append_encoded(struct hashmap_s *vocab, const char *text,
                          int *ids, size_t *seq_len, size_t max_context) {
    char **pieces = split_tokens(text);
    if (!pieces) return -1;
    size_t n = 0;
    while (pieces[n]) n++;
    int *body = get_token_ids(vocab, pieces, n);
    free_tokens(pieces);
    if (!body) return -1;
    if (*seq_len + n >= max_context) {
        free(body);
        return -1;
    }
    for (size_t i = 0; i < n; i++) ids[(*seq_len)++] = body[i];
    free(body);
    return 0;
}

static int run_generate(const struct app_config *cfg) {
    struct transformer t;
    if (model_load(&t, cfg->ckpt_path) != 0) {
        fprintf(stderr, "failed to load checkpoint %s\n", cfg->ckpt_path);
        return 1;
    }

    char *vocab_path = path_join(cfg->data_dir, "vocab.txt");
    if (!vocab_path) {
        model_free(&t);
        return 1;
    }

    struct hashmap_s vocab;
    char **id_to_token = NULL;
    size_t vocab_n = 0;
    if (hashmap_create(4096, &vocab) != 0 ||
        load_vocab_file(vocab_path, &vocab, &id_to_token, &vocab_n) != 0) {
        fprintf(stderr, "failed to load vocab %s\n", vocab_path);
        free(vocab_path);
        model_free(&t);
        return 1;
    }
    free(vocab_path);

    if (vocab_n != t.vocab_size) {
        fprintf(stderr, "vocab size %zu != checkpoint vocab %zu\n",
                vocab_n, t.vocab_size);
        free_id_to_token(id_to_token, vocab_n);
        free_vocab(&vocab);
        model_free(&t);
        return 1;
    }

    struct runtime rt;
    if (runtime_init(&rt, &t) != 0) {
        fprintf(stderr, "runtime_init failed\n");
        free_id_to_token(id_to_token, vocab_n);
        free_vocab(&vocab);
        model_free(&t);
        return 1;
    }

    int c_id = 1, asm_id = 2, eos_id = 3;
    if (strcmp(id_to_token[1], "<c>") != 0 ||
        strcmp(id_to_token[2], "<asm>") != 0 ||
        strcmp(id_to_token[3], "<eos>") != 0) {
        fprintf(stderr, "unexpected special token ids in vocab\n");
        runtime_free(&rt);
        free_id_to_token(id_to_token, vocab_n);
        free_vocab(&vocab);
        model_free(&t);
        return 1;
    }

    char **pieces = split_tokens(cfg->prompt);
    if (!pieces) {
        fprintf(stderr, "tokenize prompt failed\n");
        runtime_free(&rt);
        free_id_to_token(id_to_token, vocab_n);
        free_vocab(&vocab);
        model_free(&t);
        return 1;
    }
    size_t n_pieces = 0;
    while (pieces[n_pieces]) n_pieces++;
    int *body = get_token_ids(&vocab, pieces, n_pieces);
    free_tokens(pieces);
    if (!body) {
        fprintf(stderr, "prompt contains unknown tokens (not in vocab)\n");
        runtime_free(&rt);
        free_id_to_token(id_to_token, vocab_n);
        free_vocab(&vocab);
        model_free(&t);
        return 1;
    }

    int *ids = malloc(t.max_context * sizeof(int));
    if (!ids) {
        free(body);
        runtime_free(&rt);
        free_id_to_token(id_to_token, vocab_n);
        free_vocab(&vocab);
        model_free(&t);
        return 1;
    }

    size_t seq_len = 0;
    ids[seq_len++] = c_id;
    if (seq_len + n_pieces + 1 >= t.max_context) {
        fprintf(stderr, "prompt too long for context %zu\n", t.max_context);
        free(body);
        free(ids);
        runtime_free(&rt);
        free_id_to_token(id_to_token, vocab_n);
        free_vocab(&vocab);
        model_free(&t);
        return 1;
    }
    for (size_t i = 0; i < n_pieces; i++) ids[seq_len++] = body[i];
    ids[seq_len++] = asm_id;
    free(body);

    /*
      Every training example starts asm with the same gas header. Seeding it
      avoids the known greedy failure mode where `.` -> L2 loops forever.
    */
    const char *preamble = "\t.intel_syntax noprefix\n\t.text\n\t.globl\t";
    if (cfg->seed_preamble) {
        if (append_encoded(&vocab, preamble, ids, &seq_len, t.max_context) != 0) {
            fprintf(stderr, "failed to seed asm preamble\n");
            free(ids);
            runtime_free(&rt);
            free_id_to_token(id_to_token, vocab_n);
            free_vocab(&vocab);
            model_free(&t);
            return 1;
        }
    }

    printf("prompt:\n%s", cfg->prompt);
    if (cfg->seed_preamble)
        printf("--- seeded asm preamble ---\n%s", preamble);
    printf("--- generating ---\n");
    fflush(stdout);

    float *probs = malloc(t.vocab_size * sizeof(float));
    if (!probs) {
        free(ids);
        runtime_free(&rt);
        free_id_to_token(id_to_token, vocab_n);
        free_vocab(&vocab);
        model_free(&t);
        return 1;
    }

    int generated = 0;
    while (generated < cfg->max_new_tokens && seq_len < t.max_context) {
        if (model_forward(&t, &rt, ids, seq_len) != 0) {
            fprintf(stderr, "model_forward failed\n");
            free(probs);
            free(ids);
            runtime_free(&rt);
            free_id_to_token(id_to_token, vocab_n);
            free_vocab(&vocab);
            model_free(&t);
            return 1;
        }
        memcpy(probs, rt.probs, t.vocab_size * sizeof(float));
        size_t next = pick_next_token(probs, t.vocab_size, ids, seq_len);
        if ((int)next == eos_id) break;
        ids[seq_len++] = (int)next;
        generated++;
        fputs(id_to_token[next], stdout);
        fflush(stdout);
    }
    printf("\n--- done (%d new tokens) ---\n", generated);
    free(probs);

    free(ids);
    runtime_free(&rt);
    free_id_to_token(id_to_token, vocab_n);
    free_vocab(&vocab);
    model_free(&t);
    return 0;
}

static void cleanup_train(int *window, struct grads *g, struct runtime *rt,
                          struct transformer *t, struct dataset *ds, FILE *logf) {
    if (logf) fclose(logf);
    free(window);
    if (g) grads_free(g);
    if (rt) runtime_free(rt);
    if (t) model_free(t);
    if (ds) dataset_free(ds);
}

static int run_train(const struct app_config *cfg) {
    struct dataset ds;
    if (dataset_load(&ds, cfg->data_dir) != 0) {
        fprintf(stderr, "failed to load dataset from %s\n", cfg->data_dir);
        return 1;
    }
    printf("loaded %zu examples, %zu tokens, vocab_size=%zu\n",
           ds.num_examples, ds.token_count, ds.vocab_size);
    fflush(stdout);

    struct transformer t;
    if (cfg->resume_path) {
        if (model_load(&t, cfg->resume_path) != 0) {
            fprintf(stderr, "failed to resume from %s\n", cfg->resume_path);
            dataset_free(&ds);
            return 1;
        }
        if (t.vocab_size != ds.vocab_size) {
            fprintf(stderr, "checkpoint vocab %zu != dataset vocab %zu\n",
                    t.vocab_size, ds.vocab_size);
            model_free(&t);
            dataset_free(&ds);
            return 1;
        }
        printf("resumed %s (dim=%zu context=%zu layers=%zu heads=%zu)\n",
               cfg->resume_path, t.dim, t.max_context, t.num_layers, t.num_heads);
    } else if (model_init(&t, ds.vocab_size, cfg->dim, cfg->max_context,
                          cfg->num_layers, cfg->num_heads) != 0) {
        fprintf(stderr, "model_init failed\n");
        dataset_free(&ds);
        return 1;
    }
    fflush(stdout);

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

    int *window = malloc(t.max_context * sizeof(int));
    if (window == NULL) {
        fprintf(stderr, "window alloc failed\n");
        cleanup_train(NULL, &g, &rt, &t, &ds, NULL);
        return 1;
    }

    FILE *logf = NULL;
    if (cfg->log_path != NULL && cfg->log_path[0] != '\0') {
        const char *mode = cfg->resume_path ? "a" : "w";
        logf = fopen(cfg->log_path, mode);
        if (logf == NULL) {
            fprintf(stderr, "failed to open log: %s\n", cfg->log_path);
            cleanup_train(window, &g, &rt, &t, &ds, NULL);
            return 1;
        }
        if (!cfg->resume_path)
            fprintf(logf, "step,loss,seq_len,example\n");
        fflush(logf);
    }

    printf("training steps=%d start_step=%d lr=%g save_every=%d ckpt=%s log=%s\n",
           cfg->steps, cfg->start_step, (double)cfg->lr, cfg->save_every,
           cfg->ckpt_path, cfg->log_path ? cfg->log_path : "(none)");
    fflush(stdout);

    float first_loss = -1.0f;
    float last_loss = -1.0f;
    for (int step = 0; step < cfg->steps; step++) {
        int abs_step = cfg->start_step + step;
        size_t index = (size_t)(rand() % (int)ds.num_examples);
        size_t seq_len = 0;
        if (dataset_example_window(&ds, index, t.max_context, window, &seq_len) != 0) {
            fprintf(stderr, "failed to sample example %zu\n", index);
            cleanup_train(window, &g, &rt, &t, &ds, logf);
            return 1;
        }

        float loss = train_step(&t, &rt, &g, window, seq_len, cfg->lr);
        if (loss < 0.0f) {
            fprintf(stderr, "train_step failed at step %d\n", abs_step);
            cleanup_train(window, &g, &rt, &t, &ds, logf);
            return 1;
        }

        if (step == 0) first_loss = loss;
        last_loss = loss;

        if (logf != NULL) {
            fprintf(logf, "%d,%.6f,%zu,%zu\n", abs_step, loss, seq_len, index);
            if (step % 10 == 0) fflush(logf);
        }

        if (step % 10 == 0 || step == cfg->steps - 1) {
            printf("step %5d  loss=%.6f  seq_len=%zu  example=%zu\n",
                   abs_step, loss, seq_len, index);
            fflush(stdout);
        }

        int completed = abs_step + 1;
        int should_save = 0;
        if (cfg->save_every > 0 && completed % cfg->save_every == 0)
            should_save = 1;
        if (step == cfg->steps - 1)
            should_save = 1;

        if (should_save) {
            if (model_save(&t, cfg->ckpt_path) != 0) {
                fprintf(stderr, "model_save failed at step %d: %s\n",
                        abs_step, cfg->ckpt_path);
                cleanup_train(window, &g, &rt, &t, &ds, logf);
                return 1;
            }
            printf("saved checkpoint to %s after %d steps\n",
                   cfg->ckpt_path, completed);
            fflush(stdout);
            if (logf != NULL) fflush(logf);
        }
    }

    printf("loss %.6f -> %.6f\n", first_loss, last_loss);
    fflush(stdout);
    cleanup_train(window, &g, &rt, &t, &ds, logf);
    return 0;
}

int main(int argc, char **argv) {
    struct app_config cfg;
    int pargc = parse_args(argc, argv, &cfg);
    if (pargc != 0) return pargc < 0 ? 1 : 0;

    srand(cfg.seed);
    if (cfg.generate) return run_generate(&cfg);
    return run_train(&cfg);
}
