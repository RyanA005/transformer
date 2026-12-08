#!/usr/bin/env bash
# Desktop launcher: GPU train + GPU score (non-overlapping), optional overfit.
#
# Usage:
#   JSONL=~/evals/neural-compiler-dataset/data/dataset-50000.jsonl ./tools/desktop_curve.sh overfit
#   JSONL=... ./tools/desktop_curve.sh longrun
#   CUDA_ARCH=sm_75 JSONL=... ./tools/desktop_curve.sh overfit   # 1660 Ti
#   CUDA_ARCH=sm_89 JSONL=... ./tools/desktop_curve.sh overfit   # 4060 Ti

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PROFILE="${1:-overfit}"
JSONL="${JSONL:-$HOME/evals/neural-compiler-dataset/data/dataset-50000.jsonl}"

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

ARCH="${CUDA_ARCH:-}"
if [[ -n "$ARCH" ]]; then
  export CUDA_ARCH="$ARCH"
fi

echo "profile=$PROFILE jsonl=$JSONL arch=${CUDA_ARCH:-auto}"
python3 tools/single_gpu_curve.py \
  --profile "$PROFILE" \
  --jsonl "$JSONL" \
  --rebuild \
  --force-prepare \
  --no-target-stop
