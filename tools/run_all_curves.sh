#!/usr/bin/env bash
# One-shot laptop-cluster curve regen.
#
# Fresh clone into ~/evals (default), build all binaries, then regenerate
# serial / mpi / cuda / mpi+cuda train+val CSVs. Eval every step = smooth
# (and slow) curves.
#
# From anywhere:
#   curl -fsSL https://raw.githubusercontent.com/RyanA005/transformer/testing/validation-curve/tools/run_all_curves.sh | bash
#
# Or after clone:
#   ~/evals/transformer/tools/run_all_curves.sh
#
# Useful env:
#   EVALS_DIR=~/evals
#   REPO_URL=https://github.com/RyanA005/transformer.git
#   BRANCH=testing/validation-curve
#   DATA=/home/gpgpup/project/data_big
#   HOSTFILE=~/hosts NP=4
#   SKIP_CLONE=1 SKIP_SERIAL=1 SKIP_MPI=1 SKIP_CUDA=1 SKIP_MPI_CUDA=1
#   STEPS_SERIAL=1000 STEPS_MPI=250 STEPS_CUDA=1000 STEPS_MPI_CUDA=1000

set -euo pipefail

EVALS_DIR="${EVALS_DIR:-$HOME/evals}"
REPO_URL="${REPO_URL:-https://github.com/RyanA005/transformer.git}"
BRANCH="${BRANCH:-testing/validation-curve}"
SKIP_CLONE="${SKIP_CLONE:-0}"

REPO="${REPO:-$EVALS_DIR/transformer}"

DATA="${DATA:-/home/gpgpup/project/data_big}"
HOSTFILE="${HOSTFILE:-$HOME/hosts}"
NP="${NP:-4}"
OUT="${OUT:-$REPO/data/curves}"
CKPT_DIR="${CKPT_DIR:-$REPO/checkpoints/curves}"
WD="${WD:-$REPO}"

VAL_RATIO="${VAL_RATIO:-0.1}"
VAL_EVERY="${VAL_EVERY:-1}"
VAL_BATCHES="${VAL_BATCHES:-64}"
LR="${LR:-0.001}"
DIM="${DIM:-128}"
CONTEXT="${CONTEXT:-512}"
LAYERS="${LAYERS:-4}"
HEADS="${HEADS:-4}"
SAVE_EVERY="${SAVE_EVERY:-100}"

STEPS_SERIAL="${STEPS_SERIAL:-1000}"
STEPS_MPI="${STEPS_MPI:-250}"
STEPS_CUDA="${STEPS_CUDA:-1000}"
STEPS_MPI_CUDA="${STEPS_MPI_CUDA:-1000}"

SKIP_SERIAL="${SKIP_SERIAL:-0}"
SKIP_MPI="${SKIP_MPI:-0}"
SKIP_CUDA="${SKIP_CUDA:-0}"
SKIP_MPI_CUDA="${SKIP_MPI_CUDA:-0}"
BUILD="${BUILD:-1}"

export PATH="/usr/lib64/openmpi/bin:${PATH:-}"

die() { echo "ERROR: $*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }
log() { printf '\n======== %s ========\n' "$*"; }

# --- clone / update into ~/evals -------------------------------------------
if [[ "$SKIP_CLONE" != 1 ]]; then
  have git || die "git missing"
  mkdir -p "$EVALS_DIR"
  if [[ -d "$REPO/.git" ]]; then
    log "updating existing clone $REPO ($BRANCH)"
    git -C "$REPO" fetch origin
    git -C "$REPO" checkout "$BRANCH"
    git -C "$REPO" pull --ff-only origin "$BRANCH"
  else
    log "cloning $REPO_URL → $REPO ($BRANCH)"
    rm -rf "$REPO"
    git clone --branch "$BRANCH" "$REPO_URL" "$REPO"
  fi
fi

cd "$REPO"
OUT="${OUT:-$REPO/data/curves}"
CKPT_DIR="${CKPT_DIR:-$REPO/checkpoints/curves}"
WD="${WD:-$REPO}"
mkdir -p "$OUT" "$CKPT_DIR"

[[ -d "$DATA" ]] || die "data dir missing: $DATA (set DATA=...)"
[[ -f "$DATA/meta.json" && -f "$DATA/tokens.bin" && -f "$DATA/lengths.bin" ]] \
  || die "prepared dataset incomplete under $DATA (need meta.json tokens.bin lengths.bin)"

COMMON=(
  --data "$DATA"
  --val-ratio "$VAL_RATIO"
  --val-every "$VAL_EVERY"
  --val-batches "$VAL_BATCHES"
  --lr "$LR"
  --dim "$DIM"
  --context "$CONTEXT"
  --layers "$LAYERS"
  --heads "$HEADS"
)

log "repo=$REPO"
log "data=$DATA out=$OUT np=$NP val_every=$VAL_EVERY val_batches=$VAL_BATCHES"

if [[ "$BUILD" == 1 ]]; then
  log "building binaries in $REPO"
  [[ "$SKIP_SERIAL" == 1 ]] || make -j"$(nproc)"
  [[ "$SKIP_MPI" == 1 ]] || { have mpicc || die "mpicc missing"; make mpi; }
  if [[ "$SKIP_CUDA" != 1 || "$SKIP_MPI_CUDA" != 1 ]]; then
    have nvcc || die "nvcc missing (needed for cuda / mpi-cuda)"
    ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ' || true)"
    if [[ -n "$ARCH" ]]; then
      CUDA_ARCH="sm_${ARCH/./}"
      export CUDA_ARCH
      echo "CUDA_ARCH=$CUDA_ARCH"
    fi
  fi
  [[ "$SKIP_CUDA" == 1 ]] || make cuda-matmul
  [[ "$SKIP_MPI_CUDA" == 1 ]] || make mpi-cuda
fi

if [[ "$SKIP_SERIAL" != 1 ]]; then
  log "1/4 serial  steps=$STEPS_SERIAL"
  [[ -x ./transformer ]] || die "./transformer missing — make first"
  time ./transformer "${COMMON[@]}" \
    --steps "$STEPS_SERIAL" --save-every "$SAVE_EVERY" \
    --ckpt "$CKPT_DIR/adamw_serial_${STEPS_SERIAL}.ckpt" \
    --log "$OUT/adamw_serial_loss_${STEPS_SERIAL}.csv"
fi

if [[ "$SKIP_MPI" != 1 ]]; then
  log "2/4 mpi  np=$NP steps=$STEPS_MPI"
  have mpirun || die "mpirun missing"
  [[ -x ./transformer_mpi ]] || die "./transformer_mpi missing — make mpi"
  save_mpi=$(( SAVE_EVERY / 2 )); [[ "$save_mpi" -lt 1 ]] && save_mpi=1
  time mpirun -np "$NP" ./transformer_mpi "${COMMON[@]}" \
    --steps "$STEPS_MPI" --save-every "$save_mpi" \
    --ckpt "$CKPT_DIR/adamw_mpi_${STEPS_MPI}.ckpt" \
    --log "$OUT/adamw_mpi_loss_${STEPS_MPI}.csv"
fi

if [[ "$SKIP_CUDA" != 1 ]]; then
  log "3/4 cuda  steps=$STEPS_CUDA"
  [[ -x ./transformer_cuda_matmul ]] || die "./transformer_cuda_matmul missing — make cuda-matmul"
  time ./transformer_cuda_matmul "${COMMON[@]}" \
    --steps "$STEPS_CUDA" --save-every "$SAVE_EVERY" \
    --ckpt "$CKPT_DIR/adamw_cuda_${STEPS_CUDA}.ckpt" \
    --log "$OUT/adamw_cuda_${STEPS_CUDA}.csv"
fi

if [[ "$SKIP_MPI_CUDA" != 1 ]]; then
  log "4/4 mpi+cuda  np=$NP steps=$STEPS_MPI_CUDA hostfile=$HOSTFILE"
  have mpirun || die "mpirun missing"
  [[ -f "$HOSTFILE" ]] || die "hostfile missing: $HOSTFILE"
  [[ -x ./transformer_mpi_cuda ]] || die "./transformer_mpi_cuda missing — make mpi-cuda"
  # For multi-node, every laptop needs the same binary under WD.
  # Prefer running after this script has been cloned on each node, or rsync REPO.
  time mpirun --hostfile "$HOSTFILE" -np "$NP" --wd "$WD" \
    --mca coll_tuned_use_dynamic_rules 1 \
    --mca coll_tuned_allreduce_algorithm 4 \
    ./transformer_mpi_cuda "${COMMON[@]}" \
    --steps "$STEPS_MPI_CUDA" --save-every "$SAVE_EVERY" \
    --ckpt "$CKPT_DIR/mpi_cuda_${NP}x_${STEPS_MPI_CUDA}.ckpt" \
    --log "$OUT/mpi_cuda_${NP}x_loss_${STEPS_MPI_CUDA}.csv"
fi

log "done — CSVs:"
ls -la "$OUT"/*.csv
echo
echo "Plot loss + val_loss vs step from those files."
echo "Header: step,loss,val_loss,seq_len,example"
echo "Clone lives at: $REPO"
