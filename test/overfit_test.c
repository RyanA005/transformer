#include "helpers.h"
#include "model.h"
#include "train.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(void) {
    srand(1234);

    /*
      Memorize a short sequence to verify loss drops and checkpointing works.

      tokens {3,1,4,2} means:
        after seeing 3, predict 1
        after seeing 3,1 predict 4
        after seeing 3,1,4 predict 2
    */
    size_t vocab_size = 8, dim = 8, max_context = 16, num_layers = 1, num_heads = 2;
    struct transformer t;
    assert(model_init(&t, vocab_size, dim, max_context, num_layers, num_heads) == 0);

    struct runtime rt;
    assert(runtime_init(&rt, &t) == 0);

    struct grads g;
    assert(grads_init(&g, &t) == 0);

    int token_ids[] = {3, 1, 4, 2};
    size_t seq_len = 4;
    float lr = 0.01f, wd = 0.01f;
    int steps = 200;

    struct adam_state adam;
    assert(adam_init(&adam, &t) == 0);

    float first_loss = -1.0f;
    float last_loss = -1.0f;
    for (int step = 0; step < steps; step++) {
        float loss = train_gradients(&t, &rt, &g, token_ids, seq_len);
        assert(loss >= 0.0f);
        adam_step(&t, &adam, &g, lr, wd);
        if (step == 0) first_loss = loss;
        last_loss = loss;
    }
    adam_free(&adam);
    assert(last_loss < first_loss);
    assert(last_loss < 0.05f);

    int prefix[] = {3, 1, 4};
    assert(model_forward(&t, &rt, prefix, 3) == 0);

    size_t predicted = 0;
    for (size_t i = 1; i < vocab_size; i++)
        if (rt.probs[i] > rt.probs[predicted]) predicted = i;
    assert(predicted == 2);

    char ckpt[] = "/tmp/transformer-overfit-XXXXXX.ckpt";
    int fd = mkstemps(ckpt, 5);
    assert(fd >= 0);
    close(fd);

    assert(model_save(&t, ckpt) == 0);

    struct transformer loaded;
    assert(model_load(&loaded, ckpt) == 0);

    struct runtime loaded_rt;
    assert(runtime_init(&loaded_rt, &loaded) == 0);
    assert(model_forward(&loaded, &loaded_rt, prefix, 3) == 0);

    size_t loaded_predicted = 0;
    for (size_t i = 1; i < loaded.vocab_size; i++)
        if (loaded_rt.probs[i] > loaded_rt.probs[loaded_predicted])
            loaded_predicted = i;
    assert(loaded_predicted == predicted);

    unlink(ckpt);
    runtime_free(&loaded_rt);
    model_free(&loaded);
    grads_free(&g);
    runtime_free(&rt);
    model_free(&t);

    printf("Overfit test passed (loss %.6f -> %.6f)\n", first_loss, last_loss);
    return 0;
}
