#ifndef DATASET_H
#define DATASET_H

#include <stddef.h>
#include <stdint.h>

struct dataset {
    int32_t *tokens;     // token_count ints, examples concatenated
    uint32_t *lengths;   // num_examples
    size_t *offsets;     // num_examples; start index into tokens
    size_t num_examples;
    size_t token_count;
    size_t vocab_size;
};

/*
  Load meta.json + tokens.bin + lengths.bin from a prepare_data.py output dir.
  Returns 0 on success.
*/
int dataset_load(struct dataset *ds, const char *dir);
void dataset_free(struct dataset *ds);

/*
  Fill out_ids with one training window from example `index`.
  If the example is longer than max_tokens, pick a random contiguous window.
  Writes *out_len (always in [2, max_tokens] on success).
  Returns 0 on success, -1 if the example is too short.
*/
int dataset_example_window(const struct dataset *ds, size_t index,
                           size_t max_tokens, int *out_ids, size_t *out_len);

/*
  Deterministic prefix window for validation: take the first min(len, max_tokens)
  tokens. Same return contract as dataset_example_window.
*/
int dataset_example_prefix(const struct dataset *ds, size_t index,
                           size_t max_tokens, int *out_ids, size_t *out_len);

#endif
