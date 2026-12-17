#!/usr/bin/env bash
# Train one variant.   VARIANT=vef_fixed bash scripts/train.sh
#   VARIANT   v_fixed | v_learnable | vef_fixed | vef_learnable   (default v_fixed)
#   OUT       output folder (default runs/train_$VARIANT)
#   RESUME    checkpoint to resume from (optimizer and scheduler state included)
#   CONFIG    custom TOML instead of configs/$VARIANT.toml
# Output: checkpoints, normalisation statistics, metrics.csv/.jsonl and train.log in $OUT.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
VARIANT=${VARIANT:-v_fixed}
OUT=${OUT:-runs/train_$VARIANT}
ARGS=(--variant "$VARIANT" --out "$OUT")
[ -n "${CONFIG:-}" ] && ARGS+=(--config "$CONFIG")
[ -n "${RESUME:-}" ] && ARGS+=(--resume "$RESUME")
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py "${ARGS[@]}" 2>&1 | tee -a "$OUT/train.log"
