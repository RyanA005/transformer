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

/*
  forward -> loss -> backward WITHOUT clearing gradients first, so a batch
  can accumulate N examples' gradients into one update.
  Call zero_grads once before the first accumulate of a batch.
*/
float train_accumulate(const struct transformer *t, struct runtime *rt, struct grads *g,
                       const int *token_ids, size_t seq_len);

/* clear gradients (host memset, or the device mirror when the GPU pipeline is active) */
void zero_grads(const struct transformer *t, struct grads *g);

/* multiply gradients by s (used to turn an accumulated sum into a mean) */
void scale_grads(const struct transformer *t, struct grads *g, float s);

// w -= lr * dw  for every weight tensor
void sgd_step(struct transformer *t, const struct grads *g, float lr);

/* Adam hyperparameters, shared by the CPU and device implementations */
#define ADAM_BETA1 0.9f
#define ADAM_BETA2 0.95f
#define ADAM_EPS 1e-8f

/*
  Adam optimizer state. m/v are host moment buffers (weight_count each);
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

/* one Adam update: w -= lr * mhat / (sqrt(vhat) + eps) */
void adam_step(struct transformer *t, struct adam_state *a, struct grads *g, float lr);

/*
  Scale gradients so their global norm is at most max_norm (no-op when
  max_norm <= 0).
*/
void clip_grads(const struct transformer *t, struct grads *g, float max_norm);

/*
  training step: forward -> loss -> zero grads -> backward -> sgd
  returns loss, or -1.0f (error)
  seq_len must be >= 2
*/
float train_step(struct transformer *t, struct runtime *rt, struct grads *g,
                 const int *token_ids, size_t seq_len, float lr);

#endif // TRAIN_H
