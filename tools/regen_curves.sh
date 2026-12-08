#!/usr/bin/env bash
# Regenerate train+val loss CSVs for the four laptop-cluster run types
# (Drive folders: 1 serial, 2 mpi, 3 cuda, 4 mpi+cuda).
#
# Eval runs every step by default so plots of loss/val vs step are smooth.
# Slow is expected.
#
# Usage:
#   ./tools/regen_curves.sh              # all modes that look buildable
#   ./tools/regen_curves.sh serial cuda  # subset
#   MODE=mpi NP=4 STEPS=250 ./tools/regen_curves.sh mpi
#
# Env knobs (defaults match the Drive "Command" docs):
#   DATA, OUT, CKPT_DIR, HOSTFILE, NP, WD, VAL_RATIO, VAL_BATCHES,
#   STEPS_SERIAL, STEPS_MPI, STEPS_CUDA, STEPS_MPI_CUDA,
#   LR, DIM, CONTEXT, LAYERS, HEADS, SAVE_EVERY, BUILD=1|0

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DATA="${DATA:-data_big}"
OUT="${OUT:-data/curves}"
CKPT_DIR="${CKPT_DIR:-checkpoints/curves}"
HOSTFILE="${HOSTFILE:-$HOME/hosts}"
NP="${NP:-4}"
WD="${WD:-$ROOT}"
VAL_RATIO="${VAL_RATIO:-0.1}"
VAL_BATCHES="${VAL_BATCHES:-64}"
VAL_EVERY="${VAL_EVERY:-1}"
LR="${LR:-0.001}"
DIM="${DIM:-128}"
CONTEXT="${CONTEXT:-512}"
LAYERS="${LAYERS:-4}"
HEADS="${HEADS:-4}"
SAVE_EVERY="${SAVE_EVERY:-100}"
BUILD="${BUILD:-1}"

STEPS_SERIAL="${STEPS_SERIAL:-1000}"
STEPS_MPI="${STEPS_MPI:-250}"
STEPS_CUDA="${STEPS_CUDA:-1000}"
STEPS_MPI_CUDA="${STEPS_MPI_CUDA:-1000}"

mkdir -p "$OUT" "$CKPT_DIR"

common_flags=(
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

have() { command -v "$1" >/dev/null 2>&1; }

build_needed() {
  local mode="$1"
  case "$mode" in
    serial) [[ -x ./transformer ]] || make ;;
    mpi) [[ -x ./transformer_mpi ]] || make mpi ;;
    cuda) [[ -x ./transformer_cuda_matmul ]] || make cuda-matmul ;;
    mpi-cuda|mpi_cuda|mpi+cuda)
      [[ -x ./transformer_mpi_cuda ]] || make mpi-cuda
      ;;
  esac
}

run_serial() {
  local steps="$STEPS_SERIAL"
  local log="$OUT/adamw_serial_loss_${steps}.csv"
  local ckpt="$CKPT_DIR/adamw_serial_${steps}.ckpt"
  echo "== serial: steps=$steps log=$log =="
  time ./transformer "${common_flags[@]}" \
    --steps "$steps" --save-every "$SAVE_EVERY" \
    --ckpt "$ckpt" --log "$log"
}

run_mpi() {
  local steps="$STEPS_MPI"
  local log="$OUT/adamw_mpi_loss_${steps}.csv"
  local ckpt="$CKPT_DIR/adamw_mpi_${steps}.ckpt"
  local save_every=$(( SAVE_EVERY / 2 ))
  [[ "$save_every" -lt 1 ]] && save_every=1
  echo "== mpi: np=$NP steps=$steps log=$log =="
  time mpirun -np "$NP" ./transformer_mpi "${common_flags[@]}" \
    --steps "$steps" --save-every "$save_every" \
    --ckpt "$ckpt" --log "$log"
}

run_cuda() {
  local steps="$STEPS_CUDA"
  local log="$OUT/adamw_cuda_${steps}.csv"
  local ckpt="$CKPT_DIR/adamw_cuda_${steps}.ckpt"
  echo "== cuda: steps=$steps log=$log =="
  time ./transformer_cuda_matmul "${common_flags[@]}" \
    --steps "$steps" --save-every "$SAVE_EVERY" \
    --ckpt "$ckpt" --log "$log"
}

run_mpi_cuda() {
  local steps="$STEPS_MPI_CUDA"
  local log="$OUT/mpi_cuda_${NP}x_loss_${steps}.csv"
  local ckpt="$CKPT_DIR/mpi_cuda_${NP}x_${steps}.ckpt"
  if [[ ! -f "$HOSTFILE" ]]; then
    echo "hostfile not found: $HOSTFILE (set HOSTFILE=...)" >&2
    return 1
  fi
  echo "== mpi+cuda: np=$NP hostfile=$HOSTFILE steps=$steps log=$log =="
  # Matches Drive folder 4 / overnight: hostfile + tuned allreduce.
  time mpirun --hostfile "$HOSTFILE" -np "$NP" --wd "$WD" \
    --mca coll_tuned_use_dynamic_rules 1 \
    --mca coll_tuned_allreduce_algorithm 4 \
    ./transformer_mpi_cuda "${common_flags[@]}" \
    --steps "$steps" --save-every "$SAVE_EVERY" \
    --ckpt "$ckpt" --log "$log"
}

MODES=("$@")
if [[ ${#MODES[@]} -eq 0 ]]; then
  MODES=(serial mpi cuda mpi-cuda)
fi

if [[ ! -d "$DATA" ]]; then
  echo "data dir missing: $DATA (set DATA=... to prepared tokens)" >&2
  exit 1
fi

for mode in "${MODES[@]}"; do
  case "$mode" in
    serial|1)
      [[ "$BUILD" == 1 ]] && build_needed serial
      run_serial
      ;;
    mpi|2)
      have mpirun || { echo "mpirun not found"; exit 1; }
      [[ "$BUILD" == 1 ]] && build_needed mpi
      run_mpi
      ;;
    cuda|3)
      [[ "$BUILD" == 1 ]] && build_needed cuda
      run_cuda
      ;;
    mpi-cuda|mpi_cuda|mpi+cuda|4)
      have mpirun || { echo "mpirun not found"; exit 1; }
      [[ "$BUILD" == 1 ]] && build_needed mpi-cuda
      run_mpi_cuda
      ;;
    *)
      echo "unknown mode: $mode (serial|mpi|cuda|mpi-cuda)" >&2
      exit 1
      ;;
  esac
done

echo "done. CSVs in $OUT:"
ls -la "$OUT"/*.csv 2>/dev/null || true
