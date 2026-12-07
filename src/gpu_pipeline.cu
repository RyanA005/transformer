/*
  Full GPU training pipeline.

  A device-side mirror of the transformer weights, gradients, and runtime
  activations. The whole train step (forward -> loss -> backward -> sgd)
  launches kernels on the GPU; the host only uploads the token ids and
  downloads the loss scalar.

  The math mirrors src/model.c and src/train.c operation for operation;
  the CPU versions stay the reference implementation and the fallback path.
*/

#include "gpu_pipeline.h"
#include "gpu_matmul.h"
#include "model.h"
#include "train.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PIPELINE_THREADS 256

struct gpu_block_dev {
    float *query_weights;
    float *key_weights;
    float *value_weights;
    float *attn_output_weights;
    float *attn_norm_gamma;
    float *attn_norm_beta;
    float *mlp_norm_gamma;
    float *mlp_norm_beta;
    float *mlp_up_weights;
    float *mlp_down_weights;
};

struct gpu_ctx {
    size_t vocab_size, dim, max_seq_len, num_layers, num_heads, weight_count;
    int active;

    float *weights;   // device mirror of transformer.weights
    float *grads;     // device mirror of grads.weights

    // views into weights, same offsets as model.c's take_weights order
    float *token_embeddings;
    float *position_embeddings;
    float *unembedding_weights;
    float *final_norm_gamma;
    float *final_norm_beta;
    struct gpu_block_dev *blocks; // host array of device pointers

    // views into grads, same offsets
    float *d_token_embeddings;
    float *d_position_embeddings;
    float *d_unembedding_weights;
    float *d_final_norm_gamma;
    float *d_final_norm_beta;
    struct gpu_block_dev *grad_blocks;

    // forward caches
    float *residual;      // max_seq x dim (live residual stream)
    float *final_normed;  // max_seq x dim
    float **attn_in;      // [layer] device pointer
    float **attn_normed;
    float **Q, **K, **V;
    float **head_outputs;
    float **attn_probs;   // heads x max_seq x max_seq per layer
    float **mlp_in;
    float **mlp_normed;
    float **mlp_pre_gelu; // max_seq x 4dim per layer
    float **mlp_hidden;

    // logits / loss
    float *logits;        // max_seq x vocab
    float *dlogits;       // max_seq x vocab
    float *loss;          // scalar

    // backward scratch
    float *dresidual;     // max_seq x dim
    float *dscratch;      // max_seq x dim
    float *dscratch2;     // max_seq x dim
    float *dhidden;       // max_seq x 4dim (dK and dV live here during attn bwd)

    int *token_ids;       // max_seq

    // Adam moments (device), valid after gpu_adam_init
    float *adam_m;
    float *adam_v;
    long long adam_step_count;
    int adam_ready;

    float *norm;          // scalar scratch for the gradient norm
};

static struct gpu_ctx ctx;

/* ---------------------------------------------------------------- utils */

static int dev_malloc(float **dst, size_t count) {
    if (count == 0) { *dst = NULL; return 0; }
    if (cudaMalloc((void **)dst, count * sizeof(float)) != cudaSuccess) {
        fprintf(stderr, "gpu_pipeline: cudaMalloc %zu floats failed: %s\n",
                count, cudaGetErrorString(cudaGetLastError()));
        *dst = NULL;
        return -1;
    }
    return 0;
}

static int copy_h2d(void *dst_dev, const void *src_host, size_t bytes) {
    if (bytes == 0) return 0;
    if (cudaMemcpy(dst_dev, src_host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "gpu_pipeline: memcpy H2D failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    return 0;
}

static int copy_d2h(void *dst_host, const void *src_dev, size_t bytes) {
    if (bytes == 0) return 0;
    if (cudaMemcpy(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        fprintf(stderr, "gpu_pipeline: memcpy D2H failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    return 0;
}

static int copy_d2d(void *dst_dev, const void *src_dev, size_t bytes) {
    if (bytes == 0) return 0;
    if (cudaMemcpy(dst_dev, src_dev, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        fprintf(stderr, "gpu_pipeline: memcpy D2D failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    return 0;
}

static int dev_zero(float *dst_dev, size_t count) {
    if (count == 0) return 0;
    if (cudaMemset(dst_dev, 0, count * sizeof(float)) != cudaSuccess) {
        fprintf(stderr, "gpu_pipeline: cudaMemset failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    return 0;
}

static int check_kernel(const char *what) {
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        fprintf(stderr, "gpu_pipeline: %s failed: %s\n",
                what, cudaGetErrorString(error));
        return -1;
    }
    return 0;
}

static float **alloc_layer_ptrs(size_t layers, float *base, size_t stride) {
    float **arr = (float **)malloc(layers * sizeof(float *));
    if (arr == NULL) return NULL;
    for (size_t l = 0; l < layers; l++) arr[l] = base + l * stride;
    return arr;
}

/* --------------------------------------------------------- gpu helpers */

// every thread returns the block-wide sum of v
static __device__ float block_sum(float v, float *shared, size_t tid, size_t threads) {
    shared[tid] = v;
    __syncthreads();
    for (size_t stride = threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) shared[tid] += shared[tid + stride];
        __syncthreads();
    }
    float result = shared[0];
    /*
      Barrier before returning: the caller often reduces twice in a row and
      reuses the same buffer. Without this, a fast thread's next write to
      shared[0] can race a slow thread's read of it.
    */
    __syncthreads();
    return result;
}

static __device__ float block_max(float v, float *shared, size_t tid, size_t threads) {
    shared[tid] = v;
    __syncthreads();
    for (size_t stride = threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) shared[tid] = fmaxf(shared[tid], shared[tid + stride]);
        __syncthreads();
    }
    float result = shared[0];
    __syncthreads();
    return result;
}

/* ------------------------------------------------------------- kernels */

__global__ static void embed_kernel(const int *token_ids, const float *tok_emb,
                                    const float *pos_emb, float *residual,
                                    size_t seq_len, size_t dim) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = seq_len * dim;
    if (i >= n) return;
    size_t token = i / dim;
    residual[i] = tok_emb[token_ids[token] * dim + (i % dim)] + pos_emb[i];
}

__global__ static void add_inplace_kernel(float *acc, const float *add, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] += add[i];
}

/*
  One block per row: normalize to mean 0 / std 1, then scale and shift.
*/
__global__ static void layer_norm_kernel(const float *x, float *out,
                                         const float *gamma, const float *beta,
                                         size_t dim) {
    __shared__ float shared[PIPELINE_THREADS];
    size_t row = blockIdx.x;
    const float *xr = x + row * dim;
    float *out_row = out + row * dim;
    size_t tid = threadIdx.x;

    float sum = 0.0f;
    for (size_t i = tid; i < dim; i += blockDim.x) sum += xr[i];
    float mean = block_sum(sum, shared, tid, blockDim.x) / (float)dim;

    float sq = 0.0f;
    for (size_t i = tid; i < dim; i += blockDim.x) {
        float d = xr[i] - mean;
        sq += d * d;
    }
    float var = block_sum(sq, shared, tid, blockDim.x) / (float)dim;
    float inv_std = 1.0f / sqrtf(var + 1e-5f);

    for (size_t i = tid; i < dim; i += blockDim.x) {
        out_row[i] = (xr[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}

/*
  One block per row.
  dgamma/dbeta accumulate across rows with atomics, same as the CPU +=.
*/
__global__ static void layer_norm_backward_kernel(const float *x, const float *dout,
                                                  const float *gamma,
                                                  float *dx, float *dgamma, float *dbeta,
                                                  size_t dim) {
    __shared__ float shared[PIPELINE_THREADS];
    size_t row = blockIdx.x;
    const float *xr = x + row * dim;
    const float *dor = dout + row * dim;
    float *dxr = dx + row * dim;
    size_t tid = threadIdx.x;

    float sum = 0.0f;
    for (size_t i = tid; i < dim; i += blockDim.x) sum += xr[i];
    float mean = block_sum(sum, shared, tid, blockDim.x) / (float)dim;

    float sq = 0.0f;
    for (size_t i = tid; i < dim; i += blockDim.x) {
        float d = xr[i] - mean;
        sq += d * d;
    }
    float var = block_sum(sq, shared, tid, blockDim.x) / (float)dim;
    float inv_std = 1.0f / sqrtf(var + 1e-5f);

    float sum_dxhat = 0.0f;
    float sum_dxhat_xhat = 0.0f;
    for (size_t i = tid; i < dim; i += blockDim.x) {
        float xhat = (xr[i] - mean) * inv_std;
        float dxhat = dor[i] * gamma[i];
        atomicAdd(&dgamma[i], dor[i] * xhat);
        atomicAdd(&dbeta[i], dor[i]);
        sum_dxhat += dxhat;
        sum_dxhat_xhat += dxhat * xhat;
    }
    float mean_dxhat = block_sum(sum_dxhat, shared, tid, blockDim.x) / (float)dim;
    float mean_dxhat_xhat = block_sum(sum_dxhat_xhat, shared, tid, blockDim.x) / (float)dim;

    for (size_t i = tid; i < dim; i += blockDim.x) {
        float xhat = (xr[i] - mean) * inv_std;
        float dxhat = dor[i] * gamma[i];
        dxr[i] = inv_std * (dxhat - mean_dxhat - xhat * mean_dxhat_xhat);
    }
}

__global__ static void gelu_kernel(const float *in, float *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float sqrt_2_over_pi = 0.7978845608028654f;
    const float coeff = 0.044715f;
    float x = in[i];
    out[i] = 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + coeff * x * x * x)));
}

__global__ static void gelu_backward_kernel(const float *pre, float *dy, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float sqrt_2_over_pi = 0.7978845608028654f;
    const float coeff = 0.044715f;
    float x = pre[i];
    float x2 = x * x;
    float u = sqrt_2_over_pi * (x + coeff * x2 * x);
    float tanh_u = tanhf(u);
    float sech2 = 1.0f - tanh_u * tanh_u;
    float du = sqrt_2_over_pi * (1.0f + 3.0f * coeff * x2);
    dy[i] *= 0.5f * (1.0f + tanh_u) + 0.5f * x * sech2 * du;
}

/*
  Causal attention for one (head, query) pair per block.
  shared holds this query's scores, softmaxed in place into weights.
*/
__global__ static void attention_forward_kernel(const float *Q, const float *K,
                                                const float *V, float *probs,
                                                float *head_out,
                                                size_t dim, size_t head_dim,
                                                size_t max_seq, float scale) {
    extern __shared__ float weights[];
    size_t head = blockIdx.x;
    size_t q = blockIdx.y;
    size_t off = head * head_dim;
    size_t tid = threadIdx.x;
    const float *q_row = Q + q * dim + off;

    for (size_t k = tid; k <= q; k += blockDim.x) {
        const float *k_row = K + k * dim + off;
        float dot = 0.0f;
        for (size_t c = 0; c < head_dim; c++)
            dot += q_row[c] * k_row[c];
        weights[k] = dot * scale;
    }
    __syncthreads();

    if (tid == 0) {
        float max = weights[0];
        for (size_t k = 1; k <= q; k++)
            if (weights[k] > max) max = weights[k];
        float sum = 0.0f;
        for (size_t k = 0; k <= q; k++) {
            weights[k] = expf(weights[k] - max);
            sum += weights[k];
        }
        float *prob_row = probs + (head * max_seq + q) * max_seq;
        for (size_t k = 0; k <= q; k++) {
            weights[k] /= sum;
            prob_row[k] = weights[k];
        }
    }
    __syncthreads();

    for (size_t c = tid; c < head_dim; c += blockDim.x) {
        float sum = 0.0f;
        for (size_t k = 0; k <= q; k++)
            sum += weights[k] * V[k * dim + off + c];
        head_out[q * dim + off + c] = sum;
    }
}

/*
  Backprop through causal attention for one (head, query) pair per block.
  dQ rows are owned by exactly one block, so they are plain stores.
  dK/dV accumulate over later queries, so they use atomics.
  shared holds dw and p for this query.
*/
__global__ static void attention_backward_kernel(const float *d_head, const float *Q,
                                                 const float *K, const float *V,
                                                 const float *probs,
                                                 float *dQ, float *dK, float *dV,
                                                 size_t dim, size_t head_dim,
                                                 size_t max_seq, float scale) {
    extern __shared__ float smem[];
    float *dw = smem;
    float *p = smem + max_seq;
    __shared__ float sum_p_dw;
    size_t head = blockIdx.x;
    size_t q = blockIdx.y;
    size_t off = head * head_dim;
    size_t tid = threadIdx.x;
    const float *dhr = d_head + q * dim + off;
    const float *prob_row = probs + (head * max_seq + q) * max_seq;

    for (size_t k = tid; k <= q; k += blockDim.x) {
        const float *v_row = V + k * dim + off;
        float dot = 0.0f;
        for (size_t c = 0; c < head_dim; c++)
            dot += dhr[c] * v_row[c];
        dw[k] = dot;
        p[k] = prob_row[k];
        float *dv_row = dV + k * dim + off;
        for (size_t c = 0; c < head_dim; c++)
            atomicAdd(&dv_row[c], p[k] * dhr[c]);
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (size_t k = 0; k <= q; k++)
            sum += dw[k] * p[k];
        sum_p_dw = sum;
    }
    __syncthreads();

    for (size_t c = tid; c < head_dim; c += blockDim.x) {
        float dq = 0.0f;
        for (size_t k = 0; k <= q; k++) {
            float ds = p[k] * (dw[k] - sum_p_dw);
            dq += scale * ds * K[k * dim + off + c];
            atomicAdd(&dK[k * dim + off + c], scale * ds * Q[q * dim + off + c]);
        }
        dQ[q * dim + off + c] = dq;
    }
}

/*
  One block per target row: softmax over the vocab, dlogits = (p - onehot)/n,
  loss accumulated with one atomic per block.
*/
__global__ static void cross_entropy_kernel(const float *logits, const int *token_ids,
                                            float *dlogits, float *loss,
                                            size_t vocab, size_t n_targets) {
    __shared__ float shared[PIPELINE_THREADS];
    size_t row = blockIdx.x;
    if (row >= n_targets) return;
    const float *z = logits + row * vocab;
    float *dl = dlogits + row * vocab;
    size_t tid = threadIdx.x;

    float m = -1e30f;
    for (size_t j = tid; j < vocab; j += blockDim.x)
        m = fmaxf(m, z[j]);
    float max = block_max(m, shared, tid, blockDim.x);

    float sum = 0.0f;
    for (size_t j = tid; j < vocab; j += blockDim.x)
        sum += expf(z[j] - max);
    float denom = block_sum(sum, shared, tid, blockDim.x);

    int target = token_ids[row + 1];
    float inv_n = 1.0f / (float)n_targets;
    for (size_t j = tid; j < vocab; j += blockDim.x) {
        float p = expf(z[j] - max) / denom;
        dl[j] = p * inv_n;
        if ((int)j == target) {
            dl[j] -= inv_n;
            float p_tgt = p < 1e-12f ? 1e-12f : p;
            atomicAdd(loss, -logf(p_tgt));
        }
    }
}

/*
  Token embedding grads: scatter-add each position's residual grad into its
  token's embedding row (atomics: many positions can share a token).
  Position embeddings are 1:1 with rows, so those are plain adds.
*/
__global__ static void embed_backward_kernel(const float *dres, const int *token_ids,
                                             float *d_tok, float *d_pos,
                                             size_t seq_len, size_t dim) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = seq_len * dim;
    if (i >= n) return;
    size_t token = i / dim;
    atomicAdd(&d_tok[token_ids[token] * dim + (i % dim)], dres[i]);
    d_pos[i] += dres[i];
}

__global__ static void sgd_kernel(float *w, const float *g, float lr, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] -= lr * g[i];
}

__global__ static void scale_kernel(float *g, float s, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] *= s;
}

__global__ static void adam_kernel(float *w, const float *g, float *m, float *v,
                                   float lr, float bc1, float bc2, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float grad = g[i];
    m[i] = ADAM_BETA1 * m[i] + (1.0f - ADAM_BETA1) * grad;
    v[i] = ADAM_BETA2 * v[i] + (1.0f - ADAM_BETA2) * grad * grad;
    float mhat = m[i] / bc1;
    float vhat = v[i] / bc2;
    w[i] -= lr * mhat / (sqrtf(vhat) + ADAM_EPS);
}

/*
  Sum of squares of the gradients. Each block reduces its slice in shared
  memory, then adds one partial per block to the scalar.
*/
__global__ static void grad_norm_kernel(const float *g, float *out, size_t n) {
    __shared__ float shared[PIPELINE_THREADS];
    size_t tid = threadIdx.x;
    size_t grid_stride = (size_t)gridDim.x * blockDim.x;
    float partial = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + tid; i < n; i += grid_stride)
        partial += g[i] * g[i];
    float total = block_sum(partial, shared, tid, blockDim.x);
    if (tid == 0) atomicAdd(out, total);
}

/* -------------------------------------------------------- orchestration */

static int matmul_backward_device(const float *A, const float *B, const float *dC,
                                  float *dA, float *dB,
                                  size_t M, size_t K, size_t N,
                                  int accumulate_dA, int accumulate_dB) {
    if (dA != NULL && matmul_device(dC, B, dA, M, N, K,
                                    MATMUL_NORMAL, MATMUL_TRANSPOSE,
                                    accumulate_dA) != 0) return -1;
    if (dB != NULL && matmul_device(A, dC, dB, K, M, N,
                                    MATMUL_TRANSPOSE, MATMUL_NORMAL,
                                    accumulate_dB) != 0) return -1;
    return 0;
}

static int gpu_forward(size_t seq_len) {
    size_t dim = ctx.dim;
    size_t resid_n = seq_len * dim;
    size_t hidden_n = seq_len * 4 * dim;
    size_t head_dim = dim / ctx.num_heads;
    float scale = 1.0f / sqrtf((float)head_dim);
    unsigned resid_blocks = (unsigned)((resid_n + PIPELINE_THREADS - 1) / PIPELINE_THREADS);
    unsigned hidden_blocks = (unsigned)((hidden_n + PIPELINE_THREADS - 1) / PIPELINE_THREADS);

    embed_kernel<<<resid_blocks, PIPELINE_THREADS>>>(
        ctx.token_ids, ctx.token_embeddings, ctx.position_embeddings,
        ctx.residual, seq_len, dim);
    if (check_kernel("embed_kernel") != 0) return -1;

    for (size_t l = 0; l < ctx.num_layers; l++) {
        struct gpu_block_dev *b = &ctx.blocks[l];

        // snapshot residual before the attention LN
        if (copy_d2d(ctx.attn_in[l], ctx.residual, resid_n * sizeof(float)) != 0)
            return -1;
        layer_norm_kernel<<<(unsigned)seq_len, PIPELINE_THREADS>>>(
            ctx.attn_in[l], ctx.attn_normed[l],
            b->attn_norm_gamma, b->attn_norm_beta, dim);
        if (check_kernel("layer_norm_kernel") != 0) return -1;

        if (matmul_device(ctx.attn_normed[l], b->query_weights, ctx.Q[l],
                          seq_len, dim, dim, MATMUL_NORMAL, MATMUL_NORMAL, 0) != 0 ||
            matmul_device(ctx.attn_normed[l], b->key_weights, ctx.K[l],
                          seq_len, dim, dim, MATMUL_NORMAL, MATMUL_NORMAL, 0) != 0 ||
            matmul_device(ctx.attn_normed[l], b->value_weights, ctx.V[l],
                          seq_len, dim, dim, MATMUL_NORMAL, MATMUL_NORMAL, 0) != 0)
            return -1;

        dim3 attn_grid((unsigned)ctx.num_heads, (unsigned)seq_len);
        /*
          Shared holds this query's score row. Sized 2*max_seq because the
          compiler vectorizes the reads near k == q and can touch a few
          floats past the row (they are predicated out of the sum).
        */
        attention_forward_kernel<<<attn_grid, PIPELINE_THREADS,
                                   2 * ctx.max_seq_len * sizeof(float)>>>(
            ctx.Q[l], ctx.K[l], ctx.V[l], ctx.attn_probs[l], ctx.head_outputs[l],
            dim, head_dim, ctx.max_seq_len, scale);
        if (check_kernel("attention_forward_kernel") != 0) return -1;

        if (matmul_device(ctx.head_outputs[l], b->attn_output_weights, ctx.dscratch,
                          seq_len, dim, dim, MATMUL_NORMAL, MATMUL_NORMAL, 0) != 0)
            return -1;
        add_inplace_kernel<<<resid_blocks, PIPELINE_THREADS>>>(
            ctx.residual, ctx.dscratch, resid_n);
        if (check_kernel("add_inplace_kernel") != 0) return -1;

        // MLP
        if (copy_d2d(ctx.mlp_in[l], ctx.residual, resid_n * sizeof(float)) != 0)
            return -1;
        layer_norm_kernel<<<(unsigned)seq_len, PIPELINE_THREADS>>>(
            ctx.mlp_in[l], ctx.mlp_normed[l],
            b->mlp_norm_gamma, b->mlp_norm_beta, dim);
        if (check_kernel("layer_norm_kernel") != 0) return -1;

        if (matmul_device(ctx.mlp_normed[l], b->mlp_up_weights, ctx.mlp_pre_gelu[l],
                          seq_len, dim, 4 * dim, MATMUL_NORMAL, MATMUL_NORMAL, 0) != 0)
            return -1;
        gelu_kernel<<<hidden_blocks, PIPELINE_THREADS>>>(
            ctx.mlp_pre_gelu[l], ctx.mlp_hidden[l], hidden_n);
        if (check_kernel("gelu_kernel") != 0) return -1;

        if (matmul_device(ctx.mlp_hidden[l], b->mlp_down_weights, ctx.dscratch,
                          seq_len, 4 * dim, dim, MATMUL_NORMAL, MATMUL_NORMAL, 0) != 0)
            return -1;
        add_inplace_kernel<<<resid_blocks, PIPELINE_THREADS>>>(
            ctx.residual, ctx.dscratch, resid_n);
        if (check_kernel("add_inplace_kernel") != 0) return -1;
    }

    layer_norm_kernel<<<(unsigned)seq_len, PIPELINE_THREADS>>>(
        ctx.residual, ctx.final_normed,
        ctx.final_norm_gamma, ctx.final_norm_beta, dim);
    if (check_kernel("layer_norm_kernel") != 0) return -1;

    if (matmul_device(ctx.final_normed, ctx.unembedding_weights, ctx.logits,
                      seq_len, dim, ctx.vocab_size, MATMUL_NORMAL, MATMUL_NORMAL, 0) != 0)
        return -1;
    return 0;
}

static float gpu_loss(size_t seq_len) {
    size_t n_targets = seq_len - 1;
    if (dev_zero(ctx.loss, 1) != 0) return -1.0f;
    /*
      The last row has no target and stays zero, exactly like the CPU's
      zero_n(dlogits). Without this, a stale last row from a previous
      example leaks into the unembedding backward when accumulating.
    */
    if (dev_zero(ctx.dlogits, seq_len * ctx.vocab_size) != 0) return -1.0f;
    cross_entropy_kernel<<<(unsigned)n_targets, PIPELINE_THREADS>>>(
        ctx.logits, ctx.token_ids, ctx.dlogits, ctx.loss,
        ctx.vocab_size, n_targets);
    if (check_kernel("cross_entropy_kernel") != 0) return -1.0f;

    float loss = -1.0f;
    if (copy_d2h(&loss, ctx.loss, sizeof(float)) != 0) return -1.0f;
    return loss / (float)n_targets;
}

static int gpu_backward(size_t seq_len) {
    /*
      Accumulates into ctx.grads; the caller decides when to zero it
      (single-example steps zero first, batches accumulate across examples).
    */
    size_t dim = ctx.dim;
    size_t vocab = ctx.vocab_size;
    size_t resid_n = seq_len * dim;
    size_t hidden_n = seq_len * 4 * dim;
    size_t head_dim = dim / ctx.num_heads;
    float scale = 1.0f / sqrtf((float)head_dim);

    // logits = final_normed @ unembed
    if (matmul_backward_device(ctx.final_normed, ctx.unembedding_weights, ctx.dlogits,
                               ctx.dscratch, ctx.d_unembedding_weights,
                               seq_len, dim, vocab, 0, 1) != 0) return -1;

    layer_norm_backward_kernel<<<(unsigned)seq_len, PIPELINE_THREADS>>>(
        ctx.residual, ctx.dscratch,
        ctx.final_norm_gamma, ctx.dresidual,
        ctx.d_final_norm_gamma, ctx.d_final_norm_beta, dim);
    if (check_kernel("layer_norm_backward_kernel") != 0) return -1;

    unsigned hidden_blocks = (unsigned)((hidden_n + PIPELINE_THREADS - 1) / PIPELINE_THREADS);
    unsigned resid_blocks = (unsigned)((resid_n + PIPELINE_THREADS - 1) / PIPELINE_THREADS);

    for (size_t l = ctx.num_layers; l-- > 0; ) {
        struct gpu_block_dev *b = &ctx.blocks[l];
        struct gpu_block_dev *gb = &ctx.grad_blocks[l];

        // ---- MLP backward
        if (matmul_backward_device(ctx.mlp_hidden[l], b->mlp_down_weights, ctx.dresidual,
                                   ctx.dhidden, gb->mlp_down_weights,
                                   seq_len, 4 * dim, dim, 0, 1) != 0) return -1;

        gelu_backward_kernel<<<hidden_blocks, PIPELINE_THREADS>>>(
            ctx.mlp_pre_gelu[l], ctx.dhidden, hidden_n);
        if (check_kernel("gelu_backward_kernel") != 0) return -1;

        if (matmul_backward_device(ctx.mlp_normed[l], b->mlp_up_weights, ctx.dhidden,
                                   ctx.dscratch, gb->mlp_up_weights,
                                   seq_len, dim, 4 * dim, 0, 1) != 0) return -1;

        layer_norm_backward_kernel<<<(unsigned)seq_len, PIPELINE_THREADS>>>(
            ctx.mlp_in[l], ctx.dscratch,
            b->mlp_norm_gamma, ctx.dscratch2,
            gb->mlp_norm_gamma, gb->mlp_norm_beta, dim);
        if (check_kernel("layer_norm_backward_kernel") != 0) return -1;

        add_inplace_kernel<<<resid_blocks, PIPELINE_THREADS>>>(
            ctx.dresidual, ctx.dscratch2, resid_n);
        if (check_kernel("add_inplace_kernel") != 0) return -1;

        // ---- attention backward
        if (matmul_backward_device(ctx.head_outputs[l], b->attn_output_weights,
                                   ctx.dresidual, ctx.dscratch, gb->attn_output_weights,
                                   seq_len, dim, dim, 0, 1) != 0) return -1;

        if (dev_zero(ctx.dhidden, hidden_n) != 0) return -1; // dK + dV
        dim3 attn_grid((unsigned)ctx.num_heads, (unsigned)seq_len);
        /*
          shared layout is dw[max_seq] + p[max_seq]; sizing by max_seq keeps
          the kernel's indexing valid for every sequence length.
        */
        attention_backward_kernel<<<attn_grid, PIPELINE_THREADS,
                                    2 * ctx.max_seq_len * sizeof(float)>>>(
            ctx.dscratch, ctx.Q[l], ctx.K[l], ctx.V[l], ctx.attn_probs[l],
            ctx.dscratch2, ctx.dhidden, ctx.dhidden + seq_len * dim,
            dim, head_dim, ctx.max_seq_len, scale);
        if (check_kernel("attention_backward_kernel") != 0) return -1;

        // d_normed accumulates the Q/K/V projections' contributions
        if (dev_zero(ctx.dscratch, resid_n) != 0) return -1;
        if (matmul_backward_device(ctx.attn_normed[l], b->query_weights, ctx.dscratch2,
                                   ctx.dscratch, gb->query_weights,
                                   seq_len, dim, dim, 1, 1) != 0 ||
            matmul_backward_device(ctx.attn_normed[l], b->key_weights, ctx.dhidden,
                                   ctx.dscratch, gb->key_weights,
                                   seq_len, dim, dim, 1, 1) != 0 ||
            matmul_backward_device(ctx.attn_normed[l], b->value_weights,
                                   ctx.dhidden + seq_len * dim,
                                   ctx.dscratch, gb->value_weights,
                                   seq_len, dim, dim, 1, 1) != 0) return -1;

        layer_norm_backward_kernel<<<(unsigned)seq_len, PIPELINE_THREADS>>>(
            ctx.attn_in[l], ctx.dscratch,
            b->attn_norm_gamma, ctx.dscratch2,
            gb->attn_norm_gamma, gb->attn_norm_beta, dim);
        if (check_kernel("layer_norm_backward_kernel") != 0) return -1;

        add_inplace_kernel<<<resid_blocks, PIPELINE_THREADS>>>(
            ctx.dresidual, ctx.dscratch2, resid_n);
        if (check_kernel("add_inplace_kernel") != 0) return -1;
    }

    embed_backward_kernel<<<resid_blocks, PIPELINE_THREADS>>>(
        ctx.dresidual, ctx.token_ids,
        ctx.d_token_embeddings, ctx.d_position_embeddings,
        seq_len, dim);
    if (check_kernel("embed_backward_kernel") != 0) return -1;
    return 0;
}

/* ----------------------------------------------------------- public API */

static void gpu_free_all(void) {
    cudaFree(ctx.weights);
    cudaFree(ctx.grads);
    cudaFree(ctx.residual);
    cudaFree(ctx.final_normed);
    cudaFree(ctx.logits);
    cudaFree(ctx.dlogits);
    cudaFree(ctx.loss);
    cudaFree(ctx.dresidual);
    cudaFree(ctx.dscratch);
    cudaFree(ctx.dscratch2);
    cudaFree(ctx.dhidden);
    cudaFree(ctx.token_ids);
    cudaFree(ctx.adam_m);
    cudaFree(ctx.adam_v);
    cudaFree(ctx.norm);
    // per-layer groups share one allocation per array; the layer [0] pointer is the base
    if (ctx.attn_in) cudaFree(ctx.attn_in[0]);
    if (ctx.attn_normed) cudaFree(ctx.attn_normed[0]);
    if (ctx.Q) cudaFree(ctx.Q[0]);
    if (ctx.K) cudaFree(ctx.K[0]);
    if (ctx.V) cudaFree(ctx.V[0]);
    if (ctx.head_outputs) cudaFree(ctx.head_outputs[0]);
    if (ctx.attn_probs) cudaFree(ctx.attn_probs[0]);
    if (ctx.mlp_in) cudaFree(ctx.mlp_in[0]);
    if (ctx.mlp_normed) cudaFree(ctx.mlp_normed[0]);
    if (ctx.mlp_pre_gelu) cudaFree(ctx.mlp_pre_gelu[0]);
    if (ctx.mlp_hidden) cudaFree(ctx.mlp_hidden[0]);

    free(ctx.attn_in);
    free(ctx.attn_normed);
    free(ctx.Q);
    free(ctx.K);
    free(ctx.V);
    free(ctx.head_outputs);
    free(ctx.attn_probs);
    free(ctx.mlp_in);
    free(ctx.mlp_normed);
    free(ctx.mlp_pre_gelu);
    free(ctx.mlp_hidden);
    free(ctx.blocks);
    free(ctx.grad_blocks);
    // weight views alias ctx.weights; the block structs alias them too
    memset(&ctx, 0, sizeof(ctx));
}

int gpu_pipeline_init(const struct transformer *t) {
    if (t == NULL || t->weights == NULL) return -1;
    if (ctx.active) {
        fprintf(stderr, "gpu_pipeline: already initialized\n");
        return -1;
    }

    ctx.vocab_size = t->vocab_size;
    ctx.dim = t->dim;
    ctx.max_seq_len = t->max_context;
    ctx.num_layers = t->num_layers;
    ctx.num_heads = t->num_heads;
    ctx.weight_count = t->weight_count;

    size_t dim = t->dim;
    size_t max_seq = t->max_context;
    size_t vocab = t->vocab_size;
    size_t layers = t->num_layers;
    size_t resid_n = max_seq * dim;
    size_t hidden_n = max_seq * 4 * dim;
    size_t attn_n = ctx.num_heads * max_seq * max_seq;
    size_t logits_n = max_seq * vocab;

    if (dev_malloc(&ctx.weights, ctx.weight_count) != 0 ||
        dev_malloc(&ctx.grads, ctx.weight_count) != 0 ||
        dev_malloc(&ctx.residual, resid_n) != 0 ||
        dev_malloc(&ctx.final_normed, resid_n) != 0 ||
        dev_malloc(&ctx.logits, logits_n) != 0 ||
        dev_malloc(&ctx.dlogits, logits_n) != 0 ||
        dev_malloc(&ctx.loss, 1) != 0 ||
        dev_malloc(&ctx.norm, 1) != 0 ||
        dev_malloc(&ctx.dresidual, resid_n) != 0 ||
        dev_malloc(&ctx.dscratch, resid_n) != 0 ||
        dev_malloc(&ctx.dscratch2, resid_n) != 0 ||
        dev_malloc(&ctx.dhidden, hidden_n) != 0 ||
        cudaMalloc((void **)&ctx.token_ids, max_seq * sizeof(int)) != cudaSuccess) {
        fprintf(stderr, "gpu_pipeline: allocation failed\n");
        goto fail;
    }

    if (copy_h2d(ctx.weights, t->weights, ctx.weight_count * sizeof(float)) != 0)
        goto fail;

    // weight views, same order as model.c
    {
        float *next = ctx.weights;
        ctx.token_embeddings = next; next += vocab * dim;
        ctx.position_embeddings = next; next += max_seq * dim;
        ctx.unembedding_weights = next; next += dim * vocab;
        ctx.blocks = (struct gpu_block_dev *)malloc(layers * sizeof(struct gpu_block_dev));
        if (ctx.blocks == NULL) goto fail;
        for (size_t l = 0; l < layers; l++) {
            struct gpu_block_dev *b = &ctx.blocks[l];
            b->query_weights = next; next += dim * dim;
            b->key_weights = next; next += dim * dim;
            b->value_weights = next; next += dim * dim;
            b->attn_output_weights = next; next += dim * dim;
            b->attn_norm_gamma = next; next += dim;
            b->attn_norm_beta = next; next += dim;
            b->mlp_norm_gamma = next; next += dim;
            b->mlp_norm_beta = next; next += dim;
            b->mlp_up_weights = next; next += dim * 4 * dim;
            b->mlp_down_weights = next; next += 4 * dim * dim;
        }
        ctx.final_norm_gamma = next; next += dim;
        ctx.final_norm_beta = next; next += dim;
        if ((size_t)(next - ctx.weights) != ctx.weight_count) {
            fprintf(stderr, "gpu_pipeline: weight layout mismatch\n");
            goto fail;
        }

        // identical views into the gradient buffer
        float *gnext = ctx.grads;
        ctx.d_token_embeddings = gnext; gnext += vocab * dim;
        ctx.d_position_embeddings = gnext; gnext += max_seq * dim;
        ctx.d_unembedding_weights = gnext; gnext += dim * vocab;
        ctx.grad_blocks = (struct gpu_block_dev *)malloc(layers * sizeof(struct gpu_block_dev));
        if (ctx.grad_blocks == NULL) goto fail;
        for (size_t l = 0; l < layers; l++) {
            struct gpu_block_dev *g = &ctx.grad_blocks[l];
            g->query_weights = gnext; gnext += dim * dim;
            g->key_weights = gnext; gnext += dim * dim;
            g->value_weights = gnext; gnext += dim * dim;
            g->attn_output_weights = gnext; gnext += dim * dim;
            g->attn_norm_gamma = gnext; gnext += dim;
            g->attn_norm_beta = gnext; gnext += dim;
            g->mlp_norm_gamma = gnext; gnext += dim;
            g->mlp_norm_beta = gnext; gnext += dim;
            g->mlp_up_weights = gnext; gnext += dim * 4 * dim;
            g->mlp_down_weights = gnext; gnext += 4 * dim * dim;
        }
        ctx.d_final_norm_gamma = gnext; gnext += dim;
        ctx.d_final_norm_beta = gnext; gnext += dim;
    }

    if ((ctx.attn_in = alloc_layer_ptrs(layers, NULL, 0)) == NULL ||
        dev_malloc(&ctx.attn_in[0], layers * resid_n) != 0 ||
        (ctx.attn_normed = alloc_layer_ptrs(layers, NULL, 0)) == NULL ||
        dev_malloc(&ctx.attn_normed[0], layers * resid_n) != 0 ||
        (ctx.Q = alloc_layer_ptrs(layers, NULL, 0)) == NULL ||
        dev_malloc(&ctx.Q[0], layers * resid_n) != 0 ||
        (ctx.K = alloc_layer_ptrs(layers, NULL, 0)) == NULL ||
        dev_malloc(&ctx.K[0], layers * resid_n) != 0 ||
        (ctx.V = alloc_layer_ptrs(layers, NULL, 0)) == NULL ||
        dev_malloc(&ctx.V[0], layers * resid_n) != 0 ||
        (ctx.head_outputs = alloc_layer_ptrs(layers, NULL, 0)) == NULL ||
        dev_malloc(&ctx.head_outputs[0], layers * resid_n) != 0 ||
        (ctx.attn_probs = alloc_layer_ptrs(layers, NULL, 0)) == NULL ||
        dev_malloc(&ctx.attn_probs[0], layers * attn_n) != 0 ||
        (ctx.mlp_in = alloc_layer_ptrs(layers, NULL, 0)) == NULL ||
        dev_malloc(&ctx.mlp_in[0], layers * resid_n) != 0 ||
        (ctx.mlp_normed = alloc_layer_ptrs(layers, NULL, 0)) == NULL ||
        dev_malloc(&ctx.mlp_normed[0], layers * resid_n) != 0 ||
        (ctx.mlp_pre_gelu = alloc_layer_ptrs(layers, NULL, 0)) == NULL ||
        dev_malloc(&ctx.mlp_pre_gelu[0], layers * hidden_n) != 0 ||
        (ctx.mlp_hidden = alloc_layer_ptrs(layers, NULL, 0)) == NULL ||
        dev_malloc(&ctx.mlp_hidden[0], layers * hidden_n) != 0) {
        fprintf(stderr, "gpu_pipeline: layer allocation failed\n");
        goto fail;
    }
    for (size_t l = 0; l < layers; l++) {
        ctx.attn_in[l] = ctx.attn_in[0] + l * resid_n;
        ctx.attn_normed[l] = ctx.attn_normed[0] + l * resid_n;
        ctx.Q[l] = ctx.Q[0] + l * resid_n;
        ctx.K[l] = ctx.K[0] + l * resid_n;
        ctx.V[l] = ctx.V[0] + l * resid_n;
        ctx.head_outputs[l] = ctx.head_outputs[0] + l * resid_n;
        ctx.attn_probs[l] = ctx.attn_probs[0] + l * attn_n;
        ctx.mlp_in[l] = ctx.mlp_in[0] + l * resid_n;
        ctx.mlp_normed[l] = ctx.mlp_normed[0] + l * resid_n;
        ctx.mlp_pre_gelu[l] = ctx.mlp_pre_gelu[0] + l * hidden_n;
        ctx.mlp_hidden[l] = ctx.mlp_hidden[0] + l * hidden_n;
    }

    ctx.active = 1;
    printf("gpu_pipeline: %zu weights + activations resident on device\n",
           ctx.weight_count);
    fflush(stdout);
    return 0;

fail:
    gpu_free_all();
    return -1;
}

void gpu_pipeline_shutdown(void) {
    if (!ctx.active) {
        // still clean up any partial allocation from a failed init
        if (ctx.blocks != NULL || ctx.weights != NULL) gpu_free_all();
        return;
    }
    gpu_free_all();
}

int gpu_pipeline_active(void) {
    return ctx.active;
}

int gpu_zero_grads(void) {
    if (!ctx.active) return -1;
    return dev_zero(ctx.grads, ctx.weight_count);
}

float gpu_train_gradients(const int *token_ids, size_t seq_len) {
    if (gpu_zero_grads() != 0) return -1.0f;
    return gpu_accumulate_gradients(token_ids, seq_len);
}

float gpu_accumulate_gradients(const int *token_ids, size_t seq_len) {
    if (!ctx.active || token_ids == NULL || seq_len < 2 || seq_len > ctx.max_seq_len)
        return -1.0f;

    if (copy_h2d(ctx.token_ids, token_ids, seq_len * sizeof(int)) != 0)
        return -1.0f;
    if (gpu_forward(seq_len) != 0) return -1.0f;

    float loss = gpu_loss(seq_len);
    if (loss < 0.0f || !isfinite(loss)) return -1.0f;

    if (gpu_backward(seq_len) != 0) return -1.0f;
    return loss;
}

int gpu_scale_grads(float s) {
    if (!ctx.active) return -1;
    unsigned blocks = (unsigned)((ctx.weight_count + PIPELINE_THREADS - 1) / PIPELINE_THREADS);
    scale_kernel<<<blocks, PIPELINE_THREADS>>>(ctx.grads, s, ctx.weight_count);
    return check_kernel("scale_kernel");
}

int gpu_adam_init(void) {
    if (!ctx.active) return -1;
    if (ctx.adam_ready) return 0;
    if (dev_malloc(&ctx.adam_m, ctx.weight_count) != 0 ||
        dev_malloc(&ctx.adam_v, ctx.weight_count) != 0 ||
        dev_zero(ctx.adam_m, ctx.weight_count) != 0 ||
        dev_zero(ctx.adam_v, ctx.weight_count) != 0) {
        fprintf(stderr, "gpu_pipeline: adam init failed\n");
        return -1;
    }
    ctx.adam_step_count = 0;
    ctx.adam_ready = 1;
    return 0;
}

int gpu_adam_step(float lr) {
    if (!ctx.active || !ctx.adam_ready) return -1;
    ctx.adam_step_count++;
    float bc1 = 1.0f - powf(ADAM_BETA1, (float)ctx.adam_step_count);
    float bc2 = 1.0f - powf(ADAM_BETA2, (float)ctx.adam_step_count);
    unsigned blocks = (unsigned)((ctx.weight_count + PIPELINE_THREADS - 1) / PIPELINE_THREADS);
    adam_kernel<<<blocks, PIPELINE_THREADS>>>(
        ctx.weights, ctx.grads, ctx.adam_m, ctx.adam_v,
        lr, bc1, bc2, ctx.weight_count);
    return check_kernel("adam_kernel");
}

int gpu_clip_grads(float max_norm) {
    if (!ctx.active) return -1;
    if (max_norm <= 0.0f) return 0;
    if (dev_zero(ctx.norm, 1) != 0) return -1;
    unsigned blocks = (unsigned)((ctx.weight_count + PIPELINE_THREADS - 1) / PIPELINE_THREADS);
    grad_norm_kernel<<<blocks, PIPELINE_THREADS>>>(ctx.grads, ctx.norm, ctx.weight_count);
    if (check_kernel("grad_norm_kernel") != 0) return -1;

    float sum_sq = -1.0f;
    if (copy_d2h(&sum_sq, ctx.norm, sizeof(float)) != 0) return -1;
    if (!isfinite(sum_sq) || sum_sq < 0.0f) return -1;
    float norm = sqrtf(sum_sq);
    if (norm > max_norm)
        return gpu_scale_grads(max_norm / norm);
    return 0;
}

int gpu_sgd_step(float lr) {
    if (!ctx.active) return -1;
    unsigned blocks = (unsigned)((ctx.weight_count + PIPELINE_THREADS - 1) / PIPELINE_THREADS);
    sgd_kernel<<<blocks, PIPELINE_THREADS>>>(ctx.weights, ctx.grads, lr, ctx.weight_count);
    return check_kernel("sgd_kernel");
}

int gpu_sync_weights(struct transformer *t) {
    if (!ctx.active || t == NULL) return -1;
    if (t->weight_count != ctx.weight_count) {
        fprintf(stderr, "gpu_pipeline: weight count mismatch on sync\n");
        return -1;
    }
    return copy_d2h(t->weights, ctx.weights, ctx.weight_count * sizeof(float));
}

int gpu_sync_grads(struct grads *g) {
    if (!ctx.active || g == NULL) return -1;
    if (g->tensors.weight_count != ctx.weight_count) {
        fprintf(stderr, "gpu_pipeline: grad count mismatch on sync\n");
        return -1;
    }
    return copy_d2h(g->tensors.weights, ctx.grads, ctx.weight_count * sizeof(float));
}
