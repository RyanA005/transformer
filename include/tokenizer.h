#ifndef TOK_H
#define TOK_H

#include <stddef.h>
#include "hashmap.h"

// Each punctuation or whitespace byte is a separate token.
// The returned array ends with NULL, including for empty input.
char **split_tokens(const char *content);
void free_tokens(char **tokens);

// Initialize vocab with hashmap_create. IDs start at zero in first-seen order.
// The vocabulary owns its entries across calls. Returns 0 on success.
int encode_tokens(char **tokens, struct hashmap_s *vocab);
void free_vocab(struct hashmap_s *vocab);

// Caller frees the returned array. Unknown tokens or allocation failure return NULL.
int *get_token_ids(struct hashmap_s *vocab, char **tokens, size_t count);

// Read a text file into a caller-owned string. Returns NULL on error.
char *read_file_content(const char *path);

#endif
