#!/usr/bin/env bash
# Predict flow fields.
#   VARIANT=v_fixed bash scripts/infer.sh --test_index 45 --plot
#   VARIANT=vef_learnable bash scripts/infer.sh --input my_mesh.npz --plot
#   VARIANT=v_fixed OUT=runs/infer_all bash scripts/infer.sh --test_split
# Arguments after the script name are passed to infer.py (see python infer.py --help).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
VARIANT=${VARIANT:-v_fixed}
ARGS=(--variant "$VARIANT")
[ -n "${OUT:-}" ] && ARGS+=(--out "$OUT")
[ -n "${CKPT:-}" ] && ARGS+=(--ckpt "$CKPT")
python infer.py "${ARGS[@]}" "$@"
