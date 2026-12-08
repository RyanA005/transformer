#include "dataset.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *path_join(const char *dir, const char *name) {
    size_t n = strlen(dir) + 1 + strlen(name) + 1;
    char *path = malloc(n);
    if (path == NULL) return NULL;
    snprintf(path, n, "%s/%s", dir, name);
    return path;
}

static char *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long len = ftell(f);
    if (len < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    char *buf = malloc((size_t)len + 1);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)len, f) != (size_t)len) {
        free(buf);
        fclose(f);
        return NULL;
    }
    buf[len] = '\0';
    fclose(f);
    if (out_len) *out_len = (size_t)len;
    return buf;
}

static int json_u64(const char *json, const char *key, uint64_t *out) {
    char pattern[128];
    if (snprintf(pattern, sizeof(pattern), "\"%s\"", key) >= (int)sizeof(pattern))
        return -1;
    const char *p = strstr(json, pattern);
    if (p == NULL) return -1;
    p = strchr(p + strlen(pattern), ':');
    if (p == NULL) return -1;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    char *end = NULL;
    unsigned long long v = strtoull(p, &end, 10);
    if (end == p) return -1;
    *out = (uint64_t)v;
    return 0;
}

static void *read_exact(const char *path, size_t expected) {
    size_t n = 0;
    char *buf = read_file(path, &n);
    if (buf == NULL || n != expected) {
        free(buf);
        return NULL;
    }
    return buf;
}

void dataset_free(struct dataset *ds) {
    if (ds == NULL) return;
    free(ds->tokens);
    free(ds->lengths);
    free(ds->offsets);
    memset(ds, 0, sizeof(*ds));
}

int dataset_load(struct dataset *ds, const char *dir) {
    if (ds == NULL || dir == NULL) return -1;
    memset(ds, 0, sizeof(*ds));

    char *meta_path = path_join(dir, "meta.json");
    char *tokens_path = path_join(dir, "tokens.bin");
    char *lengths_path = path_join(dir, "lengths.bin");
    if (meta_path == NULL || tokens_path == NULL || lengths_path == NULL) {
        free(meta_path); free(tokens_path); free(lengths_path);
        return -1;
    }

    int rc = -1;
    char *meta = read_file(meta_path, NULL);
    if (meta == NULL) goto done;

    uint64_t num_examples = 0, token_count = 0, vocab_size = 0;
    if (json_u64(meta, "num_examples", &num_examples) != 0) goto done;
    if (json_u64(meta, "token_count", &token_count) != 0) goto done;
    if (json_u64(meta, "vocab_size", &vocab_size) != 0) goto done;
    if (num_examples == 0 || token_count == 0 || vocab_size == 0) goto done;

    ds->lengths = read_exact(lengths_path, num_examples * sizeof(uint32_t));
    ds->tokens = read_exact(tokens_path, token_count * sizeof(int32_t));
    ds->offsets = calloc(num_examples, sizeof(size_t));
    if (ds->lengths == NULL || ds->tokens == NULL || ds->offsets == NULL) {
        dataset_free(ds);
        goto done;
    }

    size_t cursor = 0;
    for (uint64_t i = 0; i < num_examples; i++) {
        ds->offsets[i] = cursor;
        uint32_t len = ds->lengths[i];
        if (len < 2 || cursor + len < cursor || cursor + len > token_count) {
            dataset_free(ds);
            goto done;
        }
        cursor += len;
    }
    if (cursor != token_count) {
        dataset_free(ds);
        goto done;
    }

    ds->num_examples = (size_t)num_examples;
    ds->token_count = (size_t)token_count;
    ds->vocab_size = (size_t)vocab_size;
    rc = 0;

done:
    free(meta);
    free(meta_path);
    free(tokens_path);
    free(lengths_path);
    return rc;
}

static int copy_example_slice(const struct dataset *ds, size_t index,
                              size_t start, size_t take,
                              int *out_ids, size_t *out_len) {
    if (ds == NULL || out_ids == NULL || out_len == NULL) return -1;
    if (index >= ds->num_examples || take < 2) return -1;

    size_t len = ds->lengths[index];
    if (start >= len || start + take > len) return -1;

    const int32_t *src = ds->tokens + ds->offsets[index] + start;
    for (size_t i = 0; i < take; i++)
        out_ids[i] = (int)src[i];
    *out_len = take;
    return 0;
}

int dataset_example_window(const struct dataset *ds, size_t index,
                           size_t max_tokens, int *out_ids, size_t *out_len) {
    if (ds == NULL || out_ids == NULL || out_len == NULL) return -1;
    if (index >= ds->num_examples || max_tokens < 2) return -1;

    size_t len = ds->lengths[index];
    size_t start = 0;
    size_t take = len;

    if (take > max_tokens) {
        start = (size_t)(rand() % (int)(len - max_tokens + 1));
        take = max_tokens;
    }
    return copy_example_slice(ds, index, start, take, out_ids, out_len);
}

int dataset_example_prefix(const struct dataset *ds, size_t index,
                           size_t max_tokens, int *out_ids, size_t *out_len) {
    if (ds == NULL || out_ids == NULL || out_len == NULL) return -1;
    if (index >= ds->num_examples || max_tokens < 2) return -1;

    size_t len = ds->lengths[index];
    size_t take = len < max_tokens ? len : max_tokens;
    return copy_example_slice(ds, index, 0, take, out_ids, out_len);
}
