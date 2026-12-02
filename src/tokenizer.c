#include "tokenizer.h"

#include <ctype.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int is_separator(unsigned char c) {
    return isspace(c) || ispunct(c);
}

void free_tokens(char **tokens) {
    if (!tokens) return;
    for (size_t i = 0; tokens[i]; ++i) free(tokens[i]);
    free(tokens);
}

char **split_tokens(const char *content) {
    char **tokens = calloc(strlen(content) + 1, sizeof(*tokens));
    if (!tokens) return NULL;

    size_t count = 0;
    while (*content) {
        const char *start = content++;
        if (!is_separator(*start)) {
            while (*content && !is_separator(*content)) ++content;
        }
        size_t len = content - start;
        char *token = malloc(len + 1);
        if (!token) {
            free_tokens(tokens);
            return NULL;
        }
        memcpy(token, start, len);
        token[len] = '\0';
        tokens[count++] = token;
    }
    return tokens;
}

struct vocab_entry {
    int id;
    char text[];
};

int encode_tokens(char **tokens, struct hashmap_s *vocab) {
    for (size_t i = 0; tokens[i]; ++i) {
        size_t len = strlen(tokens[i]);
        if (len > UINT32_MAX || len >= SIZE_MAX - sizeof(struct vocab_entry)) return -1;
        if (hashmap_get(vocab, tokens[i], len)) continue;
        if (hashmap_num_entries(vocab) > INT_MAX) return -1;

        struct vocab_entry *entry = malloc(sizeof(*entry) + len + 1);
        if (!entry) return -1;
        entry->id = hashmap_num_entries(vocab);
        memcpy(entry->text, tokens[i], len + 1);
        if (hashmap_put(vocab, entry->text, len, entry)) {
            free(entry);
            return -1;
        }
    }
    return 0;
}

static int free_entry(void *context, void *value) {
    (void)context;
    free(value);
    return 1; // Continue iterating.
}

void free_vocab(struct hashmap_s *vocab) {
    hashmap_iterate(vocab, free_entry, NULL);
    hashmap_destroy(vocab);
}

int *get_token_ids(struct hashmap_s *vocab, char **tokens, size_t count) {
    if (count > SIZE_MAX / sizeof(int)) return NULL;
    int *ids = malloc((count ? count : 1) * sizeof(*ids));
    if (!ids) return NULL;
    for (size_t i = 0; i < count; ++i) {
        if (!tokens[i]) goto fail;
        size_t len = strlen(tokens[i]);
        if (len > UINT32_MAX) goto fail;
        struct vocab_entry *entry = hashmap_get(vocab, tokens[i], len);
        if (!entry) goto fail;
        ids[i] = entry->id;
    }
    return ids;

fail:
    free(ids);
    return NULL;
}

char *read_file_content(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    char *content = NULL;
    if (fseek(file, 0, SEEK_END) == 0) {
        long len = ftell(file);
        if (len >= 0 && (uintmax_t)len < SIZE_MAX && fseek(file, 0, SEEK_SET) == 0) {
            content = malloc((size_t)len + 1);
            if (content && fread(content, 1, len, file) == (size_t)len) {
                content[len] = '\0';
            } else {
                free(content);
                content = NULL;
            }
        }
    }
    fclose(file);
    return content;
}

static char *unescape_token(const char *esc) {
    size_t n = strlen(esc);
    char *out = malloc(n + 1);
    if (!out) return NULL;
    size_t j = 0;
    for (size_t i = 0; i < n; i++) {
        if (esc[i] == '\\' && i + 1 < n) {
            char nxt = esc[++i];
            if (nxt == 'n') out[j++] = '\n';
            else if (nxt == 't') out[j++] = '\t';
            else if (nxt == 'r') out[j++] = '\r';
            else if (nxt == '\\') out[j++] = '\\';
            else out[j++] = nxt;
        } else {
            out[j++] = esc[i];
        }
    }
    out[j] = '\0';
    return out;
}

void free_id_to_token(char **id_to_token, size_t n) {
    if (!id_to_token) return;
    for (size_t i = 0; i < n; i++) free(id_to_token[i]);
    free(id_to_token);
}

int load_vocab_file(const char *path, struct hashmap_s *vocab,
                    char ***id_to_token, size_t *out_n) {
    if (!path || !vocab || !id_to_token || !out_n) return -1;
    *id_to_token = NULL;
    *out_n = 0;

    FILE *f = fopen(path, "r");
    if (!f) return -1;

    size_t cap = 64;
    size_t n = 0;
    char **table = calloc(cap, sizeof(*table));
    if (!table) {
        fclose(f);
        return -1;
    }

    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
            line[--len] = '\0';
        if (len == 0) continue;

        char *tab = strchr(line, '\t');
        if (!tab) goto fail;
        *tab = '\0';
        char *end = NULL;
        long id = strtol(line, &end, 10);
        if (end == line || id < 0 || (size_t)id > SIZE_MAX / 2) goto fail;

        char *tok = unescape_token(tab + 1);
        if (!tok) goto fail;

        size_t need = (size_t)id + 1;
        if (need > cap) {
            size_t ncap = cap;
            while (ncap < need) ncap *= 2;
            char **nt = realloc(table, ncap * sizeof(*nt));
            if (!nt) {
                free(tok);
                goto fail;
            }
            for (size_t i = cap; i < ncap; i++) nt[i] = NULL;
            table = nt;
            cap = ncap;
        }
        if (table[id] != NULL) {
            free(tok);
            goto fail;
        }
        table[id] = tok;
        if (need > n) n = need;

        size_t tlen = strlen(tok);
        struct vocab_entry *entry = malloc(sizeof(*entry) + tlen + 1);
        if (!entry) goto fail;
        entry->id = (int)id;
        memcpy(entry->text, tok, tlen + 1);
        if (hashmap_put(vocab, entry->text, tlen, entry)) {
            free(entry);
            goto fail;
        }
    }
    fclose(f);
    *id_to_token = table;
    *out_n = n;
    return 0;

fail:
    fclose(f);
    free_id_to_token(table, cap);
    return -1;
}
