#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef USE_MPI
#include <mpi.h>
#endif

#include "dataset.h"
#include "hashmap.h"
#include "model.h"
#include "tokenizer.h"
#include "train.h"
#ifdef USE_GPU_MATMUL
#include "gpu_matmul.h"
#include "gpu_pipeline.h"
#endif

struct app_config {
    const char *data_dir;
    const char *val_data_dir; /* optional separate prepared val dir */
    const char *ckpt_path;
    const char *log_path;
    const char *resume_path;
    const char *prompt;
    int steps;
    int start_step;
    int save_every;
    int val_every;     /* evaluate validation loss every N steps; 0 disables */
    int val_batches;   /* max val examples per eval; 0 = use all held-out */
    int max_new_tokens;
    int generate;
    int eval_val;      /* load ckpt, print one CE val_loss, exit */
    int quiet;         /* generate: print only asm tokens (no banners) */
    int seed_preamble; /* default on: inject universal asm header after <asm> */
    float lr;
    float wd;
    float val_ratio;   /* hold-out fraction when --val-data is unset; 0 disables */
    size_t dim;
    size_t max_context;
    size_t num_layers;
    size_t num_heads;
    unsigned seed;
};

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage:\n"
            "  train:  %s [--data DIR] [--val-data DIR] [--val-ratio F] [--val-every N]\n"
            "          [--val-batches N] [--steps N] [--start-step N] [--resume CKPT]\n"
            "          [--lr F] [--wd F] [--dim N] [--context N] [--layers N] [--heads N]\n"
            "          [--ckpt PATH] [--save-every N] [--log PATH] [--seed N]\n"
            "  infer:  %s --generate [--ckpt PATH] [--data DIR] [--prompt TEXT]\n"
            "          [--max-new N] [--no-preamble] [--quiet]\n"
            "  eval:   %s --eval-val --ckpt PATH [--data DIR] [--val-data DIR]\n"
            "          [--val-ratio F] [--val-batches N] [--seed N]\n",
            argv0, argv0, argv0);
}

static int parse_args(int argc, char **argv, struct app_config *cfg, int report) {
    cfg->data_dir = "data";
    cfg->val_data_dir = NULL;
    cfg->ckpt_path = "model.ckpt";
    cfg->log_path = "data/train_loss.csv";
    cfg->resume_path = NULL;
    cfg->prompt = "int add(int a, int b) {\n    return a + b;\n}\n";
    cfg->steps = 20000;
    cfg->start_step = 0;
    cfg->save_every = 1000;
    cfg->val_every = 1;   /* every step -> smooth validation curve */
    cfg->val_batches = 64;
    cfg->max_new_tokens = 128;
    cfg->generate = 0;
    cfg->eval_val = 0;
    cfg->quiet = 0;
    cfg->seed_preamble = 1;
    cfg->lr = 1e-3f;
    cfg->wd = 0.01f;
    cfg->val_ratio = 0.1f;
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
        } else if (strcmp(arg, "--eval-val") == 0) {
            cfg->eval_val = 1;
        } else if (strcmp(arg, "--quiet") == 0) {
            cfg->quiet = 1;
        } else if (strcmp(arg, "--no-preamble") == 0) {
            cfg->seed_preamble = 0;
        } else if (strcmp(arg, "--data") == 0 && val) {
            cfg->data_dir = val; i++;
        } else if (strcmp(arg, "--val-data") == 0 && val) {
            cfg->val_data_dir = val; i++;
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
        } else if (strcmp(arg, "--val-every") == 0 && val) {
            cfg->val_every = atoi(val); i++;
        } else if (strcmp(arg, "--val-batches") == 0 && val) {
            cfg->val_batches = atoi(val); i++;
        } else if (strcmp(arg, "--max-new") == 0 && val) {
            cfg->max_new_tokens = atoi(val); i++;
        } else if (strcmp(arg, "--lr") == 0 && val) {
            cfg->lr = strtof(val, NULL); i++;
        } else if (strcmp(arg, "--wd") == 0 && val) {
            cfg->wd = strtof(val, NULL); i++;
        } else if (strcmp(arg, "--val-ratio") == 0 && val) {
            cfg->val_ratio = strtof(val, NULL); i++;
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
            if (report) usage(argv[0]);
            return 1;
        } else {
            if (report) {
                fprintf(stderr, "unknown arg: %s\n", arg);
                usage(argv[0]);
            }
            return -1;
        }
    }

    if (cfg->generate) {
        if (cfg->max_new_tokens < 1) {
            if (report) fprintf(stderr, "invalid --max-new\n");
            return -1;
        }
        return 0;
    }

    if (cfg->eval_val) {
        if (cfg->val_batches < 0 || cfg->val_ratio < 0.0f || cfg->val_ratio >= 1.0f) {
            if (report) fprintf(stderr, "invalid --eval-val config\n");
            return -1;
        }
        if (cfg->val_data_dir == NULL && cfg->val_ratio <= 0.0f) {
            if (report) {
                fprintf(stderr, "--eval-val needs --val-data or --val-ratio > 0\n");
            }
            return -1;
        }
        return 0;
    }

    if (cfg->steps < 1 || cfg->start_step < 0 || cfg->lr <= 0.0f ||
        cfg->save_every < 0 || cfg->val_every < 0 || cfg->val_batches < 0 ||
        cfg->val_ratio < 0.0f || cfg->val_ratio >= 1.0f ||
        cfg->start_step > INT_MAX - cfg->steps) {
        if (report) fprintf(stderr, "invalid training config\n");
        return -1;
    }
    if (cfg->resume_path == NULL) {
        if (cfg->dim == 0 || cfg->max_context < 2 || cfg->num_layers == 0 ||
            cfg->num_heads == 0 || cfg->dim % cfg->num_heads != 0) {
            if (report) fprintf(stderr, "invalid model shape\n");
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

static int token_is_whitespace(const char *token) {
    if (*token == '\0') return 0;
    for (; *token; token++)
        if (!isspace((unsigned char)*token)) return 0;
    return 1;
}

/* Block exact loops containing non-whitespace while preserving indentation. */
static size_t pick_next_token(float *probs, size_t vocab_size,
                              const int *ids, size_t seq_len,
                              char *const *id_to_token) {
    int last = ids[seq_len - 1];
    if (seq_len >= 2 && last == ids[seq_len - 2] &&
        !token_is_whitespace(id_to_token[last]))
        probs[last] = -1e30f;

    for (size_t k = 2; k <= 8 && 2 * k <= seq_len; k++) {
        size_t start = seq_len - k;
        size_t i = 0;
        while (i < k && ids[start + i] == ids[start - k + i]) i++;
        if (i < k) continue;

        // The repeated span can be ordinary spaces and tabs in assembly.
        for (i = 0; i < k; i++) {
            if (!token_is_whitespace(id_to_token[ids[start + i]])) {
                probs[ids[start]] = -1e30f;
                break;
            }
        }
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

    if (!cfg->quiet) {
        printf("prompt:\n%s", cfg->prompt);
        if (cfg->seed_preamble)
            printf("--- seeded asm preamble ---\n%s", preamble);
        printf("--- generating ---\n");
        fflush(stdout);
    } else if (cfg->seed_preamble) {
        /* quiet correctness eval needs the seeded header in the asm text */
        fputs(preamble, stdout);
    }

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
        size_t next = pick_next_token(probs, t.vocab_size, ids, seq_len, id_to_token);
        if ((int)next == eos_id) break;
        ids[seq_len++] = (int)next;
        generated++;
        fputs(id_to_token[next], stdout);
        if (!cfg->quiet) fflush(stdout);
    }
    if (cfg->quiet) {
        fputc('\n', stdout);
        fflush(stdout);
    } else {
        printf("\n--- done (%d new tokens) ---\n", generated);
    }
    free(probs);

    free(ids);
    runtime_free(&rt);
    free_id_to_token(id_to_token, vocab_n);
    free_vocab(&vocab);
    model_free(&t);
    return 0;
}

/* Fisher-Yates shuffle of example indices for a reproducible train/val split. */
static void shuffle_indices(size_t *idx, size_t n, unsigned seed) {
    for (size_t i = n; i > 1; i--) {
        seed = seed * 1664525u + 1013904223u;
        size_t j = (size_t)(seed % (unsigned)i);
        size_t tmp = idx[i - 1];
        idx[i - 1] = idx[j];
        idx[j] = tmp;
    }
}

static int build_ratio_split(size_t num_examples, float val_ratio, unsigned seed,
                             size_t **train_idx, size_t *n_train,
                             size_t **val_idx, size_t *n_val) {
    if (num_examples < 2 || val_ratio <= 0.0f) {
        *train_idx = NULL;
        *val_idx = NULL;
        *n_train = num_examples;
        *n_val = 0;
        return 0;
    }

    size_t n_holdout = (size_t)((double)num_examples * (double)val_ratio);
    if (n_holdout < 1) n_holdout = 1;
    if (n_holdout >= num_examples) n_holdout = num_examples - 1;

    size_t *all = malloc(num_examples * sizeof(*all));
    size_t *train = malloc((num_examples - n_holdout) * sizeof(*train));
    size_t *val = malloc(n_holdout * sizeof(*val));
    if (all == NULL || train == NULL || val == NULL) {
        free(all); free(train); free(val);
        return -1;
    }
    for (size_t i = 0; i < num_examples; i++) all[i] = i;
    shuffle_indices(all, num_examples, seed ^ 0xC0FFEEu);

    *n_train = num_examples - n_holdout;
    *n_val = n_holdout;
    memcpy(train, all, *n_train * sizeof(*train));
    memcpy(val, all + *n_train, *n_val * sizeof(*val));
    free(all);
    *train_idx = train;
    *val_idx = val;
    return 0;
}

/*
  Mean next-token loss over up to max_batches validation examples.
  Uses deterministic prefixes. With MPI, examples are striped across ranks
  and the mean is reduced to rank 0.
*/
static float evaluate_split(const struct dataset *ds,
                            const size_t *indices, size_t n_indices,
                            size_t max_batches,
                            const struct transformer *t, struct runtime *rt,
                            int *window, int rank, int nprocs) {
    if (ds == NULL || indices == NULL || n_indices == 0 || t == NULL ||
        rt == NULL || window == NULL) return -1.0f;

    size_t limit = n_indices;
    if (max_batches > 0 && max_batches < limit) limit = max_batches;

    double sum = 0.0;
    size_t count = 0;
    for (size_t i = (size_t)rank; i < limit; i += (size_t)nprocs) {
        size_t seq_len = 0;
        if (dataset_example_prefix(ds, indices[i], t->max_context, window, &seq_len) != 0)
            return -1.0f;
        float loss = eval_loss(t, rt, window, seq_len);
        if (!isfinite(loss) || loss < 0.0f) return -1.0f;
        sum += (double)loss;
        count++;
    }

#ifdef USE_MPI
    if (nprocs > 1) {
        double global_sum = 0.0;
        unsigned long long global_count = 0;
        unsigned long long local_count = (unsigned long long)count;
        MPI_Allreduce(&sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&local_count, &global_count, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                      MPI_COMM_WORLD);
        if (global_count == 0) return -1.0f;
        return (float)(global_sum / (double)global_count);
    }
#endif
    if (count == 0) return -1.0f;
    return (float)(sum / (double)count);
}

#ifdef USE_MPI
static int broadcast_model(struct transformer *t, int rank) {
    uint64_t shape[] = {t->vocab_size, t->dim, t->max_context, t->num_layers, t->num_heads};
    MPI_Bcast(shape, 5, MPI_UINT64_T, 0, MPI_COMM_WORLD);

    if (rank != 0 && model_alloc(t, shape[0], shape[1], shape[2], shape[3], shape[4]) != 0) {
        fprintf(stderr, "rank %d: model allocation failed\n", rank);
        return -1;
    }
    if (t->weight_count > INT_MAX) {
        fprintf(stderr, "rank %d: model has too many parameters for MPI's int count\n", rank);
        return -1;
    }

    // Each rank constructs its own tensor pointers. Only the floats are sent.
    MPI_Bcast(t->weights, (int)t->weight_count, MPI_FLOAT, 0, MPI_COMM_WORLD);
    return 0;
}

static void average_gradients(struct grads *g, int nprocs) {
    float *weights = g->tensors.weights;
    size_t count = g->tensors.weight_count;
    MPI_Allreduce(MPI_IN_PLACE, weights, (int)count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    for (size_t i = 0; i < count; i++) weights[i] /= (float)nprocs;
}
#endif

static int run_train(const struct app_config *cfg, int rank, int nprocs) {
    struct dataset ds = {0};
    struct dataset val_ds = {0};
    struct transformer t = {0};
    struct runtime rt = {0};
    struct grads g = {0};
    struct adam_state adam = {0};
    int *window = NULL;
    size_t *train_idx = NULL;
    size_t *val_idx = NULL;
    size_t n_train = 0;
    size_t n_val = 0;
    int own_val_dataset = 0;
    FILE *logf = NULL;
    int rc = 1;
    int validation_enabled = 0;

    if (dataset_load(&ds, cfg->data_dir) != 0) {
        fprintf(stderr, "rank %d: failed to load dataset from %s\n", rank, cfg->data_dir);
        goto done;
    }
    if (ds.num_examples < (size_t)nprocs) {
        if (rank == 0) fprintf(stderr, "training requires at least one example per rank\n");
        goto done;
    }

    if (cfg->val_data_dir != NULL && cfg->val_data_dir[0] != '\0') {
        if (dataset_load(&val_ds, cfg->val_data_dir) != 0) {
            fprintf(stderr, "rank %d: failed to load val dataset from %s\n",
                    rank, cfg->val_data_dir);
            goto done;
        }
        if (val_ds.vocab_size != ds.vocab_size) {
            if (rank == 0) {
                fprintf(stderr, "val vocab %zu != train vocab %zu\n",
                        val_ds.vocab_size, ds.vocab_size);
            }
            goto done;
        }
        own_val_dataset = 1;
        n_train = ds.num_examples;
        n_val = val_ds.num_examples;
        train_idx = malloc(n_train * sizeof(*train_idx));
        val_idx = malloc(n_val * sizeof(*val_idx));
        if (train_idx == NULL || val_idx == NULL) goto done;
        for (size_t i = 0; i < n_train; i++) train_idx[i] = i;
        for (size_t i = 0; i < n_val; i++) val_idx[i] = i;
    } else if (cfg->val_ratio > 0.0f && cfg->val_every > 0) {
        if (build_ratio_split(ds.num_examples, cfg->val_ratio, cfg->seed,
                              &train_idx, &n_train, &val_idx, &n_val) != 0) {
            fprintf(stderr, "rank %d: failed to build train/val split\n", rank);
            goto done;
        }
    } else {
        n_train = ds.num_examples;
        train_idx = malloc(n_train * sizeof(*train_idx));
        if (train_idx == NULL) goto done;
        for (size_t i = 0; i < n_train; i++) train_idx[i] = i;
        n_val = 0;
    }

    validation_enabled = (cfg->val_every > 0 && n_val > 0);
    if (n_train < (size_t)nprocs) {
        if (rank == 0) fprintf(stderr, "training requires at least one train example per rank\n");
        goto done;
    }

    if (rank == 0) {
        printf("loaded %zu examples, %zu tokens, vocab_size=%zu\n",
               ds.num_examples, ds.token_count, ds.vocab_size);
        if (validation_enabled) {
            if (own_val_dataset) {
                printf("validation: %zu examples from %s (every %d steps, batches=%d)\n",
                       n_val, cfg->val_data_dir, cfg->val_every,
                       cfg->val_batches > 0 ? cfg->val_batches : (int)n_val);
            } else {
                printf("validation: hold-out %.1f%% -> %zu train / %zu val "
                       "(every %d steps, batches=%d)\n",
                       (double)cfg->val_ratio * 100.0, n_train, n_val, cfg->val_every,
                       cfg->val_batches > 0 ? cfg->val_batches : (int)n_val);
            }
        } else {
            printf("validation: disabled\n");
        }
        if (cfg->resume_path) {
            if (model_load(&t, cfg->resume_path) != 0) {
                fprintf(stderr, "failed to resume from %s\n", cfg->resume_path);
                goto done;
            }
            printf("resumed %s (dim=%zu context=%zu layers=%zu heads=%zu)\n",
                   cfg->resume_path, t.dim, t.max_context, t.num_layers, t.num_heads);
        } else if (model_init(&t, ds.vocab_size, cfg->dim, cfg->max_context,
                              cfg->num_layers, cfg->num_heads) != 0) {
            fprintf(stderr, "model_init failed\n");
            goto done;
        }
        fflush(stdout);
    }

#ifdef USE_MPI
    if (nprocs > 1 && broadcast_model(&t, rank) != 0) goto done;
#endif

    if (t.vocab_size != ds.vocab_size) {
        fprintf(stderr, "rank %d: model vocab %zu != dataset vocab %zu\n",
                rank, t.vocab_size, ds.vocab_size);
        goto done;
    }
    if (runtime_init(&rt, &t) != 0 || grads_init(&g, &t) != 0) {
        fprintf(stderr, "rank %d: failed to initialize training buffers\n", rank);
        goto done;
    }

#ifdef USE_GPU_MATMUL
    if (gpu_pipeline_init(&t) != 0) {
        fprintf(stderr, "rank %d: gpu pipeline init failed\n", rank);
        goto done;
    }
#endif

    if (adam_init(&adam, &t) != 0) {
        fprintf(stderr, "rank %d: adam init failed\n", rank);
        goto done;
    }
#ifdef USE_GPU_MATMUL
    /* device moments live in the pipeline; must come after gpu_pipeline_init */
    if (gpu_pipeline_active() && gpu_adam_init() != 0) {
        fprintf(stderr, "rank %d: device adam init failed\n", rank);
        goto done;
    }
#endif

    window = malloc(t.max_context * sizeof(*window));
    if (window == NULL) {
        fprintf(stderr, "rank %d: window alloc failed\n", rank);
        goto done;
    }

    if (rank == 0 && cfg->log_path != NULL && cfg->log_path[0] != '\0') {
        const char *mode = cfg->resume_path ? "a" : "w";
        logf = fopen(cfg->log_path, mode);
        if (logf == NULL) {
            fprintf(stderr, "failed to open log: %s\n", cfg->log_path);
            goto done;
        }
        if (!cfg->resume_path)
            fprintf(logf, "step,loss,val_loss,seq_len,example\n");
        fflush(logf);
    }

    if (rank == 0) {
        printf("training steps=%d start_step=%d lr=%g wd=%g save_every=%d ckpt=%s log=%s\n",
               cfg->steps, cfg->start_step, (double)cfg->lr, (double)cfg->wd, cfg->save_every,
               cfg->ckpt_path, cfg->log_path ? cfg->log_path : "(none)");
        if (nprocs > 1)
            printf("MPI ranks=%d, examples per update=%d\n", nprocs, nprocs);
        fflush(stdout);
    }

    // Sample from this rank's stripe of the train index list.
    size_t local_examples = 1 + (n_train - 1 - (size_t)rank) / (size_t)nprocs;
    if (nprocs > 1) srand(cfg->seed + 0x9e3779b9u * (unsigned)rank);

    const struct dataset *val_source = own_val_dataset ? &val_ds : &ds;
    float first_loss = -1.0f;
    float last_loss = -1.0f;
    float last_val_loss = -1.0f;
    struct timespec step_start, step_end;
    for (int step = 0; step < cfg->steps; step++) {
        clock_gettime(CLOCK_MONOTONIC, &step_start);
        int abs_step = cfg->start_step + step;
        size_t local_pick = (size_t)rand() % local_examples;
        size_t train_pos = (size_t)rank + local_pick * (size_t)nprocs;
        size_t index = train_idx[train_pos];
        size_t seq_len = 0;
        if (dataset_example_window(&ds, index, t.max_context, window, &seq_len) != 0) {
            fprintf(stderr, "rank %d: failed to sample example %zu\n", rank, index);
            goto done;
        }

        float loss = train_gradients(&t, &rt, &g, window, seq_len);
        if (!isfinite(loss) || loss < 0.0f) {
            fprintf(stderr, "rank %d: gradient computation failed at step %d\n", rank, abs_step);
            goto done;
        }

        int report_step = step % 10 == 0 || step == cfg->steps - 1;
        int do_val = validation_enabled &&
                     (step == 0 || step == cfg->steps - 1 ||
                      ((abs_step + 1) % cfg->val_every == 0));
#ifdef USE_MPI
        if (nprocs > 1) {
#ifdef USE_GPU_MATMUL
            /* gradients live on the device; bring them to the host for the reduce */
            if (gpu_pipeline_active() && gpu_export_grads(g.tensors.weights) != 0) {
                fprintf(stderr, "rank %d: gradient export failed at step %d\n", rank, abs_step);
                goto done;
            }
#endif
            average_gradients(&g, nprocs);
#ifdef USE_GPU_MATMUL
            /* write the reduced gradients back into the device pipeline */
            if (gpu_pipeline_active() && gpu_import_grads(g.tensors.weights) != 0) {
                fprintf(stderr, "rank %d: gradient import failed at step %d\n", rank, abs_step);
                goto done;
            }
#endif
            if (report_step || do_val || (cfg->log_path && cfg->log_path[0] != '\0')) {
                float sum_loss = 0.0f;
                MPI_Reduce(&loss, &sum_loss, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
                if (rank == 0) loss = sum_loss / (float)nprocs;
            }
        }
#endif
        adam_step(&t, &adam, &g, cfg->lr, cfg->wd);

        float val_loss = -1.0f;
        int have_val = 0;
        if (do_val) {
            val_loss = evaluate_split(val_source, val_idx, n_val,
                                      (size_t)cfg->val_batches, &t, &rt, window,
                                      rank, nprocs);
            if (!isfinite(val_loss) || val_loss < 0.0f) {
                fprintf(stderr, "rank %d: validation failed at step %d\n", rank, abs_step);
                goto done;
            }
            have_val = 1;
            if (rank == 0) last_val_loss = val_loss;
        }

        clock_gettime(CLOCK_MONOTONIC, &step_end);
        double step_ms = (step_end.tv_sec - step_start.tv_sec) * 1e3 +
                         (step_end.tv_nsec - step_start.tv_nsec) / 1e6;
        double tokens_per_s = seq_len * 1e3 / step_ms;

        if (rank != 0) continue;
        if (step == 0) first_loss = loss;
        last_loss = loss;

        if (logf != NULL) {
            if (have_val)
                fprintf(logf, "%d,%.6f,%.6f,%zu,%zu\n",
                        abs_step, loss, val_loss, seq_len, index);
            else
                fprintf(logf, "%d,%.6f,,%zu,%zu\n",
                        abs_step, loss, seq_len, index);
            if (step % 10 == 0 || have_val) fflush(logf);
        }
        /* CSV gets every step; console stays sparse even when val runs every step. */
        if (report_step) {
            if (have_val) {
                printf("step %5d  loss=%.6f  val=%.6f  seq_len=%zu  example=%zu  "
                       "%.1f ms  %.0f tok/s\n",
                       abs_step, loss, val_loss, seq_len, index, step_ms, tokens_per_s);
            } else {
                printf("step %5d  loss=%.6f  seq_len=%zu  example=%zu  %.1f ms  %.0f tok/s\n",
                       abs_step, loss, seq_len, index, step_ms, tokens_per_s);
            }
            fflush(stdout);
        }

        int completed = abs_step + 1;
        if ((cfg->save_every > 0 && completed % cfg->save_every == 0) ||
            step == cfg->steps - 1) {
#ifdef USE_GPU_MATMUL
            /* the training weights live on the device; sync before writing */
            if (gpu_sync_weights(&t) != 0) {
                fprintf(stderr, "weight sync failed before save at step %d\n", abs_step);
                goto done;
            }
#endif
            if (model_save(&t, cfg->ckpt_path) != 0) {
                fprintf(stderr, "model_save failed at step %d: %s\n",
                        abs_step, cfg->ckpt_path);
                goto done;
            }
            printf("saved checkpoint to %s after %d steps\n", cfg->ckpt_path, completed);
            fflush(stdout);
            if (logf != NULL) fflush(logf);
        }
    }

    if (rank == 0) {
        if (validation_enabled && last_val_loss >= 0.0f)
            printf("loss %.6f -> %.6f  (last val=%.6f)\n",
                   first_loss, last_loss, last_val_loss);
        else
            printf("loss %.6f -> %.6f\n", first_loss, last_loss);
        if (nprocs > 1)
            printf("processed %llu training examples in %d updates\n",
                   (unsigned long long)cfg->steps * (unsigned)nprocs, cfg->steps);
        fflush(stdout);
    }
    rc = 0;

done:
    if (logf) fclose(logf);
    free(window);
    free(train_idx);
    free(val_idx);
#ifdef USE_GPU_MATMUL
    gpu_pipeline_shutdown();
#endif
    adam_free(&adam);
    grads_free(&g);
    runtime_free(&rt);
    model_free(&t);
    if (own_val_dataset) dataset_free(&val_ds);
    dataset_free(&ds);
    return rc;
}

/* One-shot CE validation for a checkpoint (used by curve scoring). */
static int run_eval_val(const struct app_config *cfg) {
    struct dataset ds = {0};
    struct dataset val_ds = {0};
    struct transformer t = {0};
    struct runtime rt = {0};
    int *window = NULL;
    size_t *train_idx = NULL;
    size_t *val_idx = NULL;
    size_t n_train = 0;
    size_t n_val = 0;
    int own_val_dataset = 0;
    int rc = 1;
    const struct dataset *val_source = NULL;

    if (dataset_load(&ds, cfg->data_dir) != 0) {
        fprintf(stderr, "failed to load dataset from %s\n", cfg->data_dir);
        goto done;
    }
    if (model_load(&t, cfg->ckpt_path) != 0) {
        fprintf(stderr, "failed to load checkpoint %s\n", cfg->ckpt_path);
        goto done;
    }
    if (t.vocab_size != ds.vocab_size) {
        fprintf(stderr, "model vocab %zu != dataset vocab %zu\n",
                t.vocab_size, ds.vocab_size);
        goto done;
    }

    if (cfg->val_data_dir != NULL && cfg->val_data_dir[0] != '\0') {
        if (dataset_load(&val_ds, cfg->val_data_dir) != 0) {
            fprintf(stderr, "failed to load val dataset from %s\n", cfg->val_data_dir);
            goto done;
        }
        if (val_ds.vocab_size != ds.vocab_size) {
            fprintf(stderr, "val vocab %zu != train vocab %zu\n",
                    val_ds.vocab_size, ds.vocab_size);
            goto done;
        }
        own_val_dataset = 1;
        n_val = val_ds.num_examples;
        val_idx = malloc(n_val * sizeof(*val_idx));
        if (val_idx == NULL) goto done;
        for (size_t i = 0; i < n_val; i++) val_idx[i] = i;
        val_source = &val_ds;
    } else {
        if (build_ratio_split(ds.num_examples, cfg->val_ratio, cfg->seed,
                              &train_idx, &n_train, &val_idx, &n_val) != 0) {
            fprintf(stderr, "failed to build train/val split\n");
            goto done;
        }
        val_source = &ds;
    }
    if (n_val == 0) {
        fprintf(stderr, "no validation examples\n");
        goto done;
    }

    if (runtime_init(&rt, &t) != 0) {
        fprintf(stderr, "runtime_init failed\n");
        goto done;
    }
#ifdef USE_GPU_MATMUL
    if (gpu_pipeline_init(&t) != 0) {
        fprintf(stderr, "gpu pipeline init failed\n");
        goto done;
    }
#endif
    window = malloc(t.max_context * sizeof(*window));
    if (window == NULL) {
        fprintf(stderr, "window alloc failed\n");
        goto done;
    }

    float val_loss = evaluate_split(val_source, val_idx, n_val,
                                    (size_t)cfg->val_batches, &t, &rt, window,
                                    0, 1);
    if (!isfinite(val_loss) || val_loss < 0.0f) {
        fprintf(stderr, "validation failed\n");
        goto done;
    }
    printf("val_loss=%.6f\n", val_loss);
    fflush(stdout);
    rc = 0;

done:
    free(window);
    free(train_idx);
    free(val_idx);
#ifdef USE_GPU_MATMUL
    gpu_pipeline_shutdown();
#endif
    runtime_free(&rt);
    model_free(&t);
    if (own_val_dataset) dataset_free(&val_ds);
    dataset_free(&ds);
    return rc;
}

int main(int argc, char **argv) {
    int rank = 0;
    int nprocs = 1;
#ifdef USE_MPI
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
#endif

    struct app_config cfg;
    int pargc = parse_args(argc, argv, &cfg, rank == 0);
    int rc = pargc < 0 ? 1 : 0;
    if (pargc == 0) {
        srand(cfg.seed);
        if (cfg.generate) {
            if (rank == 0) rc = run_generate(&cfg);
        } else if (cfg.eval_val) {
            if (rank == 0) rc = run_eval_val(&cfg);
        } else {
            rc = run_train(&cfg, rank, nprocs);
#ifdef USE_MPI
            // A failed rank must release peers waiting in a collective.
            if (rc != 0 && nprocs > 1) MPI_Abort(MPI_COMM_WORLD, rc);
#endif
        }
    }
#ifdef USE_MPI
    if (pargc == 0 && (cfg.generate || cfg.eval_val))
        MPI_Bcast(&rc, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
#endif
#ifdef USE_GPU_MATMUL
    matmul_kernel_shutdown();
#endif
    return rc;
}
