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
    int batch;         /* examples per update; grads are averaged over them */
    float lr;
    int opt_adam;      /* 0 = sgd, 1 = adam */
    float clip;        /* max grad norm; 0 = off */
    int warmup;        /* linear lr warmup steps; 0 = off */
    float min_lr;      /* cosine decay floor */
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
            "          [--lr F] [--min-lr F] [--warmup N] [--opt sgd|adam]\n"
            "          [--clip F] [--batch N] [--dim N] [--context N] [--layers N]\n"
            "          [--heads N] [--ckpt PATH] [--save-every N] [--log PATH] [--seed N]\n"
            "  infer:  %s --generate [--ckpt PATH] [--data DIR] [--prompt TEXT]\n"
            "          [--max-new N] [--no-preamble]\n",
            argv0, argv0);
}

static int parse_args(int argc, char **argv, struct app_config *cfg, int report) {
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
    cfg->batch = 1;
    cfg->lr = 1e-3f;
    cfg->opt_adam = 0;
    cfg->clip = 0.0f;
    cfg->warmup = 0;
    cfg->min_lr = 0.0f;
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
        } else if (strcmp(arg, "--batch") == 0 && val) {
            cfg->batch = atoi(val); i++;
        } else if (strcmp(arg, "--start-step") == 0 && val) {
            cfg->start_step = atoi(val); i++;
        } else if (strcmp(arg, "--save-every") == 0 && val) {
            cfg->save_every = atoi(val); i++;
        } else if (strcmp(arg, "--max-new") == 0 && val) {
            cfg->max_new_tokens = atoi(val); i++;
        } else if (strcmp(arg, "--lr") == 0 && val) {
            cfg->lr = strtof(val, NULL); i++;
        } else if (strcmp(arg, "--opt") == 0 && val) {
            if (strcmp(val, "adam") == 0) cfg->opt_adam = 1;
            else if (strcmp(val, "sgd") == 0) cfg->opt_adam = 0;
            else {
                if (report) fprintf(stderr, "unknown --opt: %s\n", val);
                return -1;
            }
            i++;
        } else if (strcmp(arg, "--clip") == 0 && val) {
            cfg->clip = strtof(val, NULL); i++;
        } else if (strcmp(arg, "--warmup") == 0 && val) {
            cfg->warmup = atoi(val); i++;
        } else if (strcmp(arg, "--min-lr") == 0 && val) {
            cfg->min_lr = strtof(val, NULL); i++;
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

    if (cfg->steps < 1 || cfg->start_step < 0 || cfg->lr <= 0.0f ||
        cfg->batch < 1 || cfg->clip < 0.0f || cfg->warmup < 0 ||
        cfg->min_lr < 0.0f ||
        cfg->save_every < 0 || cfg->start_step > INT_MAX - cfg->steps) {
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
        size_t next = pick_next_token(probs, t.vocab_size, ids, seq_len, id_to_token);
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

/*
  Linear warmup to --lr over --warmup steps, then cosine decay to --min-lr
  over the remaining run. Pure host math; the optimizer just takes lr_t.
*/
static float lr_schedule(const struct app_config *cfg, int abs_step) {
    float base = cfg->lr;
    int total = cfg->start_step + cfg->steps;
    int warm = cfg->warmup;
    if (warm > 0 && abs_step < warm)
        return base * (float)(abs_step + 1) / (float)warm;
    if (total <= warm) return base;
    float progress = (float)(abs_step - warm) / (float)(total - warm);
    if (progress < 0.0f) progress = 0.0f;
    if (progress > 1.0f) progress = 1.0f;
    return cfg->min_lr + 0.5f * (base - cfg->min_lr) *
           (1.0f + cosf(3.14159265358979f * progress));
}

static int run_train(const struct app_config *cfg, int rank, int nprocs) {
    struct dataset ds = {0};
    struct transformer t = {0};
    struct runtime rt = {0};
    struct grads g = {0};
    struct adam_state adam = {0};
    int *window = NULL;
    FILE *logf = NULL;
    int rc = 1;

    if (dataset_load(&ds, cfg->data_dir) != 0) {
        fprintf(stderr, "rank %d: failed to load dataset from %s\n", rank, cfg->data_dir);
        goto done;
    }
    if (ds.num_examples < (size_t)nprocs) {
        if (rank == 0) fprintf(stderr, "training requires at least one example per rank\n");
        goto done;
    }
    if (rank == 0) {
        printf("loaded %zu examples, %zu tokens, vocab_size=%zu\n",
               ds.num_examples, ds.token_count, ds.vocab_size);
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
    if (cfg->opt_adam) {
        if (adam_init(&adam, &t) != 0) {
            fprintf(stderr, "rank %d: adam init failed\n", rank);
            goto done;
        }
#ifdef USE_GPU_MATMUL
        /* device moments live in the pipeline */
        if (gpu_pipeline_active() && gpu_adam_init() != 0) {
            fprintf(stderr, "rank %d: device adam init failed\n", rank);
            goto done;
        }
#endif
    }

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
            fprintf(logf, "step,loss,seq_len,example\n");
        fflush(logf);
    }

    if (rank == 0) {
        printf("training steps=%d start_step=%d lr=%g opt=%s clip=%g warmup=%d batch=%d "
               "save_every=%d ckpt=%s log=%s\n",
               cfg->steps, cfg->start_step, (double)cfg->lr,
               cfg->opt_adam ? "adam" : "sgd", (double)cfg->clip, cfg->warmup, cfg->batch,
               cfg->save_every, cfg->ckpt_path, cfg->log_path ? cfg->log_path : "(none)");
        if (nprocs > 1)
            printf("MPI ranks=%d, examples per update=%d\n", nprocs, nprocs);
        fflush(stdout);
    }

    // Sample from indices rank, rank + nprocs, ... so a batch has no duplicates.
    size_t local_examples = 1 + (ds.num_examples - 1 - (size_t)rank) / (size_t)nprocs;
    if (nprocs > 1) srand(cfg->seed + 0x9e3779b9u * (unsigned)rank);

    float first_loss = -1.0f;
    float last_loss = -1.0f;
    struct timespec step_start, step_end;
    for (int step = 0; step < cfg->steps; step++) {
        clock_gettime(CLOCK_MONOTONIC, &step_start);
        int abs_step = cfg->start_step + step;

        /*
          One update = --batch examples. Gradients are zeroed once, each
          example accumulates into them, then they're scaled into a mean
          before the optimizer applies lr.
        */
        zero_grads(&t, &g);
        float batch_loss = 0.0f;
        size_t batch_tokens = 0;
        size_t last_index = 0;
        for (int example = 0; example < cfg->batch; example++) {
            size_t index = (size_t)rank + ((size_t)rand() % local_examples) * (size_t)nprocs;
            size_t seq_len = 0;
            if (dataset_example_window(&ds, index, t.max_context, window, &seq_len) != 0) {
                fprintf(stderr, "rank %d: failed to sample example %zu\n", rank, index);
                goto done;
            }

            float example_loss = train_accumulate(&t, &rt, &g, window, seq_len);
            if (!isfinite(example_loss) || example_loss < 0.0f) {
                fprintf(stderr, "rank %d: gradient computation failed at step %d\n",
                        rank, abs_step);
                goto done;
            }
            batch_loss += example_loss;
            batch_tokens += seq_len;
            last_index = index;
        }
        scale_grads(&t, &g, 1.0f / (float)cfg->batch);
        float loss = batch_loss / (float)cfg->batch;
        float lr = lr_schedule(cfg, abs_step);

        int report_step = step % 10 == 0 || step == cfg->steps - 1;
#ifdef USE_MPI
        if (nprocs > 1) {
            average_gradients(&g, nprocs);
            if (report_step || (cfg->log_path && cfg->log_path[0] != '\0')) {
                float sum_loss = 0.0f;
                MPI_Reduce(&loss, &sum_loss, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
                if (rank == 0) loss = sum_loss / (float)nprocs;
            }
        }
#endif
        clip_grads(&t, &g, cfg->clip);
        if (cfg->opt_adam)
            adam_step(&t, &adam, &g, lr);
        else
            sgd_step(&t, &g, lr);
        clock_gettime(CLOCK_MONOTONIC, &step_end);
        double step_ms = (step_end.tv_sec - step_start.tv_sec) * 1e3 +
                         (step_end.tv_nsec - step_start.tv_nsec) / 1e6;
        double tokens_per_s = batch_tokens * 1e3 / step_ms;

        if (rank != 0) continue;
        if (step == 0) first_loss = loss;
        last_loss = loss;

        if (logf != NULL) {
            fprintf(logf, "%d,%.6f,%zu,%zu\n", abs_step, loss, batch_tokens, last_index);
            if (step % 10 == 0) fflush(logf);
        }
        if (report_step) {
            printf("step %5d  loss=%.6f  lr=%.2e  batch=%d  tokens=%zu  example=%zu  %.1f ms  %.0f tok/s\n",
                   abs_step, loss, (double)lr, cfg->batch, batch_tokens, last_index,
                   step_ms, tokens_per_s);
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
    adam_free(&adam);
#ifdef USE_GPU_MATMUL
    gpu_pipeline_shutdown();
#endif
    grads_free(&g);
    runtime_free(&rt);
    model_free(&t);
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
        } else {
            rc = run_train(&cfg, rank, nprocs);
#ifdef USE_MPI
            // A failed rank must release peers waiting in a collective.
            if (rc != 0 && nprocs > 1) MPI_Abort(MPI_COMM_WORLD, rc);
#endif
        }
    }
#ifdef USE_MPI
    if (pargc == 0 && cfg.generate)
        MPI_Bcast(&rc, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
#endif
#ifdef USE_GPU_MATMUL
    matmul_kernel_shutdown();
#endif
    return rc;
}
