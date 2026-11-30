#include "tokenizer.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    struct hashmap_s vocab;
    assert(hashmap_create(8, &vocab) == 0);

    char **empty = split_tokens("");
    assert(empty && !empty[0]);
    free_tokens(empty);

    char **source = split_tokens("return e;\n");
    assert(source && encode_tokens(source, &vocab) == 0);
    free_tokens(source);

    char **assembly = split_tokens("\tadd\teax, eax\n");
    const char *expected[] = {"\t", "add", "\t", "eax", ",", " ", "eax", "\n"};
    const size_t count = sizeof(expected) / sizeof(expected[0]);
    assert(assembly);
    for (size_t i = 0; i < count; ++i) {
        assert(assembly[i] && strcmp(assembly[i], expected[i]) == 0);
    }
    assert(assembly[count] == NULL);
    assert(get_token_ids(&vocab, assembly, count) == NULL);
    assert(encode_tokens(assembly, &vocab) == 0);

    // Space and newline already have IDs 1 and 4 from the C snippet.
    const int expected_ids[] = {5, 6, 5, 7, 8, 1, 7, 4};
    int *ids = get_token_ids(&vocab, assembly, count);
    assert(ids);
    for (size_t i = 0; i < count; ++i) assert(ids[i] == expected_ids[i]);

    free(ids);
    free_tokens(assembly);
    free_vocab(&vocab);
    puts("Tokenizer test passed");
    return 0;
}
