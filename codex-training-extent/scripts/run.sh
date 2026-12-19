#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HUB="${HUB:-$AUDIT_WORK/hf/hub}"
export UP="${UP:-$SCRATCH/upstream}"
export LINEAGE="${LINEAGE:-$PWD/../codex-lineage/results}"
export OUT="${OUT:-$PWD/results}"
export TMPDIR="$PWD/work" CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export HF_HOME="$TMPDIR" XDG_CACHE_HOME="$TMPDIR" TORCH_HOME="$TMPDIR"
export OMP_NUM_THREADS="${THREADS:-6}" MKL_NUM_THREADS="${THREADS:-6}" OPENBLAS_NUM_THREADS="${THREADS:-6}" RAYON_NUM_THREADS=3
mkdir -p "$OUT" "$TMPDIR"
for stage in sources demo weights aux orthogonal control tokens pairs summary bounds calibrate check figure audit_report; do
  echo "$stage"
  "${PYTHON:-python3}" -B "scripts/$stage.py"
done
