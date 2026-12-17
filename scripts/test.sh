#!/usr/bin/env bash
# Test one variant on the 200 official test meshes.   VARIANT=vef_fixed bash scripts/test.sh
#   VARIANT   v_fixed | v_learnable | vef_fixed | vef_learnable | all   (default all)
#   CKPT      checkpoint to test instead of the released one (needs a single VARIANT)
#   OUT       output folder (default runs/test_$VARIANT)
#   N_QUAL    number of test cases to plot (default 0)
# With the released checkpoint the metrics are compared with variants.toml (exit 1 on a mismatch).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
VARIANT=${VARIANT:-all}
[ "$VARIANT" = all ] && LIST=(v_fixed v_learnable vef_fixed vef_learnable) || LIST=("$VARIANT")
export PYTHONUNBUFFERED=1
for v in "${LIST[@]}"; do
    out=${OUT:-runs/test_$v}
    ARGS=(--variant "$v" --out "$out" --n_qual "${N_QUAL:-0}")
    [ -n "${CKPT:-}" ] && ARGS+=(--ckpt "$CKPT")
    mkdir -p "$out"
    python test.py "${ARGS[@]}" 2>&1 | tee "$out/test.log"
done
