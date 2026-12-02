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

/*
  Load prepare_data.py vocab.txt (id\\ttoken per line, escapes \\n \\t \\r \\\\).
  vocab must already be hashmap_create'd. Fills id_to_token[0..*out_n).
  Returns 0 on success.
*/
int load_vocab_file(const char *path, struct hashmap_s *vocab,
                    char ***id_to_token, size_t *out_n);
void free_id_to_token(char **id_to_token, size_t n);

#endif
