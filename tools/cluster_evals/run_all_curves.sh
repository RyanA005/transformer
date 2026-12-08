#!/usr/bin/env bash
# One-shot laptop-cluster curve regen for RyanA005/transformer.
#
# Clones into ~/evals/transformer (testing/validation-curve), builds
# serial/mpi/cuda/mpi-cuda, regenerates train+val CSVs (eval every step).
#
# After it finishes, upload ONLY the CSVs from:
#   ~/evals/transformer/data/curves/*.csv
# into Google Drive folder:
#   5 - validation curves
#   https://drive.google.com/drive/folders/1zK-DK7rL8BNGV2H9yLrgKF1WtSorpZ2J
#
# See README.md in this directory.

set -euo pipefail

EVALS_DIR="${EVALS_DIR:-$HOME/evals}"
REPO_URL="${REPO_URL:-https://github.com/RyanA005/transformer.git}"
BRANCH="${BRANCH:-testing/validation-curve}"
SKIP_CLONE="${SKIP_CLONE:-0}"
REPO="${REPO:-$EVALS_DIR/transformer}"

DATA="${DATA:-/home/gpgpup/project/data_big}"
HOSTFILE="${HOSTFILE:-$HOME/hosts}"
NP="${NP:-4}"
OUT="${OUT:-}"
CKPT_DIR="${CKPT_DIR:-}"
WD="${WD:-}"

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
PREP_WORKERS="${PREP_WORKERS:-1}"

DRIVE_FOLDER_ID="1zK-DK7rL8BNGV2H9yLrgKF1WtSorpZ2J"
DRIVE_FOLDER_URL="https://drive.google.com/drive/folders/${DRIVE_FOLDER_ID}"

# Correctness eval (generate asm → compile → run saved tests)
JSONL="${JSONL:-/home/gpgpup/project/dataset_combined.jsonl}"
CORRECTNESS_LIMIT="${CORRECTNESS_LIMIT:-64}"
CORRECTNESS_MAX_NEW="${CORRECTNESS_MAX_NEW:-512}"
SKIP_CORRECTNESS="${SKIP_CORRECTNESS:-0}"

export PATH="/usr/lib64/openmpi/bin:${PATH:-}"

die() { echo "ERROR: $*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }
log() { printf '\n======== %s ========\n' "$*"; }

if [[ "$SKIP_CLONE" != 1 ]]; then
  have git || die "git missing"
  mkdir -p "$EVALS_DIR"
  if [[ -d "$REPO/.git" ]]; then
    log "updating existing clone $REPO ($BRANCH)"
    git -C "$REPO" fetch origin
    git -C "$REPO" checkout "$BRANCH"
    git -C "$REPO" pull --ff-only origin "$BRANCH" || \
      git -C "$REPO" reset --hard "origin/$BRANCH"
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

# mpi+cuda workers need the same tree under the same absolute path
if [[ "$PREP_WORKERS" == 1 && "$SKIP_MPI_CUDA" != 1 && -f "$HOSTFILE" ]]; then
  log "rsyncing $REPO to worker hosts from $HOSTFILE"
  mapfile -t HOSTS < <(awk '/^[^#]/ {print $1}' "$HOSTFILE" | grep -v '^$' || true)
  me="$(hostname -I 2>/dev/null | awk '{print $1}')"
  for host in "${HOSTS[@]}"; do
    [[ -z "$host" ]] && continue
    if [[ -n "$me" && "$host" == "$me" ]]; then
      echo "skip self $host"
      continue
    fi
    echo "rsync → $host:$REPO"
    ssh -o StrictHostKeyChecking=accept-new "$host" "mkdir -p '$(dirname "$REPO")'"
    rsync -a --delete \
      --exclude '.git' \
      --exclude 'data/curves' \
      --exclude 'checkpoints' \
      "$REPO/" "$host:$REPO/"
  done
fi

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
  # CPU binary is required for --generate / correctness even when serial training is skipped
  if [[ "$SKIP_SERIAL" != 1 || "$SKIP_CORRECTNESS" != 1 ]]; then
    make -j"$(nproc)"
  fi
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

  # rebuild on workers so GPU arch matches each machine
  if [[ "$PREP_WORKERS" == 1 && "$SKIP_MPI_CUDA" != 1 && -f "$HOSTFILE" ]]; then
    mapfile -t HOSTS < <(awk '/^[^#]/ {print $1}' "$HOSTFILE" | grep -v '^$' || true)
    me="$(hostname -I 2>/dev/null | awk '{print $1}')"
    for host in "${HOSTS[@]}"; do
      [[ -z "$host" || ( -n "$me" && "$host" == "$me" ) ]] && continue
      echo "build mpi-cuda on $host"
      ssh "$host" "export PATH=/usr/lib64/openmpi/bin:\$PATH; cd '$REPO' && make mpi-cuda"
    done
  fi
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
  time mpirun --hostfile "$HOSTFILE" -np "$NP" --wd "$WD" \
    --mca coll_tuned_use_dynamic_rules 1 \
    --mca coll_tuned_allreduce_algorithm 4 \
    ./transformer_mpi_cuda "${COMMON[@]}" \
    --steps "$STEPS_MPI_CUDA" --save-every "$SAVE_EVERY" \
    --ckpt "$CKPT_DIR/mpi_cuda_${NP}x_${STEPS_MPI_CUDA}.ckpt" \
    --log "$OUT/mpi_cuda_${NP}x_loss_${STEPS_MPI_CUDA}.csv"
fi

run_correctness() {
  local label="$1"
  local ckpt="$2"
  local bin="$3"
  local step="$4"
  [[ "$SKIP_CORRECTNESS" == 1 ]] && return 0
  [[ -f "$JSONL" ]] || die "JSONL for correctness missing: $JSONL (set JSONL=...)"
  [[ -x "$bin" ]] || die "binary missing for correctness: $bin"
  log "correctness eval ($label) limit=$CORRECTNESS_LIMIT"
  python3 "$REPO/tools/correctness_eval.py" \
    --ckpt "$ckpt" \
    --data "$DATA" \
    --jsonl "$JSONL" \
    --bin "$bin" \
    --val-ratio "$VAL_RATIO" \
    --seed 1337 \
    --limit "$CORRECTNESS_LIMIT" \
    --max-new "$CORRECTNESS_MAX_NEW" \
    --step "$step" \
    --out "$OUT/correctness_${label}.csv" \
    --details "$OUT/correctness_${label}_details.csv"
}

# Generate/correctness always uses the CPU binary; checkpoints are portable.
CORR_BIN="$REPO/transformer"
if [[ "$SKIP_SERIAL" != 1 ]]; then
  run_correctness serial \
    "$CKPT_DIR/adamw_serial_${STEPS_SERIAL}.ckpt" \
    "$CORR_BIN" \
    "$STEPS_SERIAL"
fi
if [[ "$SKIP_CUDA" != 1 ]]; then
  run_correctness cuda \
    "$CKPT_DIR/adamw_cuda_${STEPS_CUDA}.ckpt" \
    "$CORR_BIN" \
    "$STEPS_CUDA"
fi
if [[ "$SKIP_MPI" != 1 ]]; then
  run_correctness mpi \
    "$CKPT_DIR/adamw_mpi_${STEPS_MPI}.ckpt" \
    "$CORR_BIN" \
    "$STEPS_MPI"
fi
if [[ "$SKIP_MPI_CUDA" != 1 ]]; then
  run_correctness mpi_cuda \
    "$CKPT_DIR/mpi_cuda_${NP}x_${STEPS_MPI_CUDA}.ckpt" \
    "$CORR_BIN" \
    "$STEPS_MPI_CUDA"
fi

log "done — CSVs to upload:"
ls -la "$OUT"/*.csv
cat <<EOF

NEXT STEP (required):
  Upload ONLY these CSV files to Google Drive folder:
    $DRIVE_FOLDER_URL
  Folder id: $DRIVE_FOLDER_ID
  Local path: $OUT/*.csv

Do NOT upload checkpoints.

Loss CSV header:
  step,loss,val_loss,seq_len,example
Correctness CSV header:
  step,total,generated_rate,syntax_rate,link_rate,run_rate,return_rate,array_rate,pass_rate,ckpt
EOF
