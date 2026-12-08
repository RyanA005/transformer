**Transformer**

This project is a full transformer written from scratch in C.

**Fresh desktop / one GPU (1660 Ti etc.)**

Install `gcc`, `make`, `python3`, the NVIDIA driver, and `nvcc`. The dataset
is not in git. Experimental fast path (cuBLAS matmuls + cheap evals):

```sh
git clone --branch cursor/cublas-longrun-ab2b https://github.com/RyanA005/transformer.git
cd transformer

# nice graphs fast (64-example overfit, context 512)
JSONL=/path/to/dataset.jsonl ./tools/desktop_1660.sh overfit

# wild 500k-step run with sparse cheap correctness
JSONL=/path/to/dataset.jsonl ./tools/desktop_1660.sh longrun
```

Or call the driver directly:

```sh
python3 tools/single_gpu_curve.py --profile overfit --jsonl /path/to/dataset.jsonl --rebuild
python3 tools/single_gpu_curve.py --profile longrun --jsonl /path/to/dataset.jsonl --rebuild
```

Defaults on this branch: context **512**, correctness on **short C only**,
parallel `--jobs`, and CE `val_loss` every N steps (not every step) so
training stays fast. cuBLAS backs device GEMMs (`TRANSFORMER_NO_CUBLAS=1`
falls back to the tiled kernel).


**Prepare data**

```sh
python3 tools/prepare_data.py /path/to/dataset.jsonl -o data --val-ratio 0.1
```

`--val-ratio` still writes the full set under `data/`, and also creates
`data/train` and `data/val` with a shared vocab for explicit splits.

**CPU training**

```sh
make
./transformer --data data --steps 100 --ckpt serial.ckpt --log data/serial_loss.csv

# or with an explicit prepared split:
./transformer --data data/train --val-data data/val --steps 100 \
  --ckpt serial.ckpt --log data/serial_loss.csv

make mpi
mpirun -np 4 ./transformer_mpi --data data --steps 100 --ckpt mpi.ckpt --log data/mpi_loss.csv
```

Training defaults to a 10% hold-out (`--val-ratio 0.1`) and evaluates mean
validation loss **every step** (`--val-every 1`), capped at 64 examples
(`--val-batches 64`). That is slower, but the CSV gets a smooth train +
validation curve for plotting. The log header is
`step,loss,val_loss,seq_len,example` (`val_loss` is blank only on steps that
skip eval). Disable with `--val-ratio 0` or `--val-every 0`.

To regenerate the four laptop-cluster CSV curves (serial / mpi / cuda /
mpi+cuda), see `tools/cluster_evals/` (script + agent README).

**Correctness eval** (functional, not CE): generate asm from held-out `c`,
then compile/run against the dataset’s saved tests — same checks as
neural-compiler-dataset `test.py`:

```sh
python3 tools/correctness_eval.py \
  --ckpt model.ckpt --data data_big \
  --jsonl /path/to/dataset.jsonl --limit 64 \
  --bin ./transformer --out data/curves/correctness.csv
```

Reports graded rates: `syntax_rate`, `link_rate`, `run_rate`, `return_rate`,
`array_rate`, and strict `pass_rate`. Validation `val_loss` is still next-token
cross-entropy for smooth training curves.

**CUDA training**

The CUDA build runs the whole training step on the GPU. Weights, gradients,
and all forward/backward activations stay resident in a device-side mirror
(`src/gpu_pipeline.cu`), so the host only uploads token ids and downloads
the loss scalar. Layer norm, attention, GELU, cross entropy, and the SGD
update all run as kernels; weights sync back to the host only for
checkpoint saves. Validation uses a forward-only device path (`gpu_eval_loss`).

```sh
make cuda-test
make cuda-step-test
make cuda-matmul
./transformer_cuda_matmul --data data --save-every 10 --steps 100 --ckpt cuda.ckpt --log data/cuda_loss.csv
```

`cuda-step-test` trains a tiny model on the CPU path and on the GPU from
identical weights and checks that losses and updated weights agree.

The default CUDA architecture is `sm_75`. Override it when building for a
different GPU, for example `make cuda-matmul CUDA_ARCH=sm_80`.

Each rank reads the same prepared dataset and randomly samples one
example from its own subset on each update. Provide at least as many examples as ranks.
Rank 0 initializes or resumes the model and broadcasts its weight buffer. The ranks compute
their gradients locally, then use `MPI_Allreduce` to sum the gradients, divide the result
by the number of ranks, and apply the same SGD update.

**Structs**

There are three important structs:

  transformer   learned weights

  runtime       activations + forward caches + buffers used in backward

  grads         a clone of transformer weights used for training updates


**Training Step**

  1. model_forward - fill runtime caches and logits

  2. cross_entropy_next_token - compute loss, write rt->dlogits

  3. grads_zero - clear gradients

  4. model_backward - create gradients from dlogits

  5. sgd_step - actual update: w -= lr * dw


**Constants**

  vocab_size - unique token count

  dim - residual / embedding width

  max_context - longest sequence we can allocate

  num_layers - number of transformer blocks

  num_heads - attention heads: head_dim = dim / num_heads

  hidden_dim - 4 * dim


**Loss and Dlogits**

the intuition, as always, is that probability for supervised next token(f(i) = y) should be 1 while all others are 0.

loss is determined with -log probability over the softmax:

  p = softmax(z)

  contribution to loss:  -log(p[y])

softmax + cross entropy gradient for any position:

  dL/dz_i = p_i - 1[i == y]

raise the logit of the correct token, lower everything else


**Calculus**

Matmul:

Forward

  C = A @ B

  A is M x K,  B is K x N,  C is M x N

Backward

  dA = dC @ B^T      (M x N)(N x K) -> M x K

  dB = A^T @ dC      (K x M)(M x N) -> K x N

Residual add:

Forward

  residual = x + update

Backward

  d(update) = dresidual

  d(x)      = dresidual

Layer normalization:

Forward

  xhat_i = (x_i - mean) * inv_std

  y_i    = xhat_i * gamma[i] + beta[i]

Backward

  dgamma[i] += sum_over_rows  dout[i] * xhat[i]

  dbeta[i]  += sum_over_rows  dout[i]

  dxhat_i = dout_i * gamma[i]

Gelu grad:

Forward

  u = sqrt(2/pi) * (x + 0.044715 * x^3)

  tanh_u = tanh(u)

  sech2  = 1 - tanh_u^2

  du     = sqrt(2/pi) * (1 + 3 * 0.044715 * x^2)

Backward

  gelu'(x) = 0.5 * (1 + tanh_u) + 0.5 * x * sech2 * du

Softmax:

Forward

  p = softmax(s)

Backward

  ds_i = p_i * ( dp_i - sum_j p_j * dp_j )


**Code**

  Makefile - builds with entry at main.c

  src/model.c - structs, init, forward pass

  src/train.c - grads, loss, backward, SGD

  src/helpers.c - matmul / softmax / gelu / randf

  src/normalization.c - layer_norm

  src/main.c - entrypoint

  include/model.h

  include/train.h

  include/helpers.h

  include/normalization.h
