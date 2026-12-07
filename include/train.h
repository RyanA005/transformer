#ifndef TRAIN_H
#define TRAIN_H

#include "model.h"

struct grads {
    struct transformer tensors;   // same layout as the model weights
};

int grads_init(struct grads *g, const struct transformer *t);
void grads_free(struct grads *g);
void grads_zero(struct grads *g);

/*
  next token cross entropy.

  token_ids = {3, 1, 4, 2}
   position 0's logits should select 1
   position 1's logits should select 4
   position 2's logits should select 2
  last token has no target

  also writes rt->dlogits = (softmax(logits) - onehot) / n_targets so backward starts there
*/
float cross_entropy_next_token(struct runtime *rt, const int *token_ids);

int model_backward(const struct transformer *t, struct runtime *rt,
                   struct grads *g, const int *token_ids);

/* Compute the local loss and gradients without updating the weights. */
float train_gradients(const struct transformer *t, struct runtime *rt, struct grads *g,
                      const int *token_ids, size_t seq_len);

// w -= lr * dw  for every weight tensor
void sgd_step(struct transformer *t, const struct grads *g, float lr);

/* Adam(W) hyperparameters, shared by the CPU and device implementations */
#define ADAM_BETA1 0.9f
#define ADAM_BETA2 0.95f
#define ADAM_EPS 1e-8f

/*
  AdamW optimizer state. m/v are host moment buffers (weight_count each);
  on the device path the moments live in the GPU pipeline instead and the
  host buffers are simply unused. Moments are not saved in checkpoints:
  resuming restarts them at zero.
*/
struct adam_state {
    float *m, *v;
    long long step;
};

int adam_init(struct adam_state *a, const struct transformer *t);
void adam_free(struct adam_state *a);

/* one AdamW update: decoupled weight decay, w -= lr * (mhat/(sqrt(vhat)+eps) + wd*w) */
void adam_step(struct transformer *t, struct adam_state *a, struct grads *g,
               float lr, float wd);

/*
  training step: forward -> loss -> zero grads -> backward -> sgd
  returns loss, or -1.0f (error)
  seq_len must be >= 2
*/
float train_step(struct transformer *t, struct runtime *rt, struct grads *g,
                 const int *token_ids, size_t seq_len, float lr);

#endif // TRAIN_H
