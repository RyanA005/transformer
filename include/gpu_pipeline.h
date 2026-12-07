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
  train_gradients/adam_step dispatch here automatically, and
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

/* device-side AdamW: moments live in the pipeline, valid after gpu_adam_init */
int gpu_adam_init(void);
int gpu_adam_step(float lr, float wd);

/* copy device weights back into t->weights (for checkpointing) */
int gpu_sync_weights(struct transformer *t);

/* copy the whole device gradient buffer to/from a host array
   (for MPI allreduce across ranks) */
int gpu_export_grads(float *host_out);
int gpu_import_grads(const float *host_in);

/* copy the AdamW moments and step count off/onto the device (checkpointing) */
int gpu_adam_export(float *m_out, float *v_out, long long *step_out);
int gpu_adam_import(const float *m_in, const float *v_in, long long step);

#ifdef __cplusplus
}
#endif

#endif //GPU_PIPELINE_H
