#ifndef GPU_PIPELINE_H
#define GPU_PIPELINE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct transformer;

/*
  Keeps a device-side mirror of the model weights, gradients, and every
  forward/backward activation, so a whole training step runs on the GPU
  with no PCIe round trips.

  Lifecycle: gpu_pipeline_init after model_init/model_load, then
  train_gradients/sgd_step dispatch here automatically, and
  gpu_pipeline_shutdown before the model is freed.
  gpu_sync_weights copies the updated weights back to the host, which
  model_save needs before writing a checkpoint.
*/

int gpu_pipeline_init(const struct transformer *t);
void gpu_pipeline_shutdown(void);
int gpu_pipeline_active(void);

/*
  forward -> cross entropy -> zero grads -> backward, all on device.
  Returns the loss, or -1.0f on error.
*/
float gpu_train_gradients(const int *token_ids, size_t seq_len);

/* forward -> loss -> backward without clearing gradients (grad accumulation) */
float gpu_accumulate_gradients(const int *token_ids, size_t seq_len);

int gpu_zero_grads(void);
int gpu_scale_grads(float s);

/* device-side w -= lr * g over every weight */
int gpu_sgd_step(float lr);

/* copy device weights back into t->weights (for checkpointing) */
int gpu_sync_weights(struct transformer *t);

/* copy device gradients back into g->tensors.weights (debugging/tests) */
struct grads;
int gpu_sync_grads(struct grads *g);

/* Adam on the device (moments live in the pipeline, initialized to zero) */
int gpu_adam_init(void);
int gpu_adam_step(float lr);

/* scale device gradients so their global norm is at most max_norm */
int gpu_clip_grads(float max_norm);

#ifdef __cplusplus
}
#endif

#endif //GPU_PIPELINE_H
