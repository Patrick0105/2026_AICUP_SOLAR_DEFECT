#!/usr/bin/env bash
# Final submission from the provided intermediate outputs (bit-identical to the last upload).
#   bash scripts/reproduce_final.sh            CPU, uses outputs/final_cache.json (U-Net results)
#   bash scripts/reproduce_final.sh --unet     re-runs the two U-Net models first (weights/unet/*.pt, GPU recommended)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}
DEVICE=${DEVICE:-cpu}
TEST=${TEST_ROOT:-9_30_test_set}
OUT=${OUT:-outputs/final_submission.json}
CACHE=outputs/final_cache.json
if [ "${1:-}" = "--unet" ]; then
  CACHE=${UNET_CACHE:-outputs/unet_cache_rerun.json}
  rm -f "$CACHE"
fi
$PY src/make_final.py --config configs/final.json --test-root "$TEST/test" --test-images "$TEST/test_images.csv" \
    --device "$DEVICE" --cache "$CACHE" --out "$OUT"
$PY - "$OUT" <<'PY'
import hashlib, sys
h = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()
ref = "1612e567bd4e86a7bf3cdebd6bd3a53fa305eeaf68ca8cb3bb5034a87d7cbf1f"
print(sys.argv[1], h)
print("identical to the final upload" if h == ref else "differs from the final upload (sha256 " + ref[:12] + "...)")
PY
