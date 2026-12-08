#!/usr/bin/env bash
# Fast desktop launcher for a 1660 Ti (sm_75) on ryan-desktop.
# Branch: cursor/cublas-longrun-ab2b
#
# Usage (on the desktop):
#   JSONL=~/evals/dataset_combined.jsonl ./tools/desktop_1660.sh overfit
#   JSONL=~/evals/dataset_combined.jsonl ./tools/desktop_1660.sh longrun
#
# overfit  -> 64 examples, frequent cheap scores, nice curves fast
# longrun  -> 500k steps, sparse cheap scores, cuBLAS train loop

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PROFILE="${1:-overfit}"
JSONL="${JSONL:-$HOME/evals/dataset_combined.jsonl}"
OUT="${OUT:-$ROOT/data/curves/desktop_${PROFILE}.csv}"
CUDA_ARCH="${CUDA_ARCH:-sm_75}"
export CUDA_ARCH

if [[ ! -f "$JSONL" ]]; then
  echo "ERROR: set JSONL to your dataset jsonl (not found: $JSONL)" >&2
  exit 1
fi

case "$PROFILE" in
  overfit|longrun|default) ;;
  *)
    echo "usage: $0 [overfit|longrun|default]" >&2
    exit 1
    ;;
esac

echo "profile=$PROFILE arch=$CUDA_ARCH jsonl=$JSONL out=$OUT"
# Force rebuild so cuBLAS-linked binaries are used.
python3 tools/single_gpu_curve.py \
  --profile "$PROFILE" \
  --jsonl "$JSONL" \
  --rebuild \
  --no-target-stop \
  --out "$OUT"
