#!/usr/bin/env bash
# Final submission (outputs/final_upload.json is the file uploaded last).
#   bash scripts/reproduce_final.sh            CPU; U-Net results from outputs/final_cache.json -> bit-identical to the upload
#   bash scripts/reproduce_final.sh --unet     re-runs the two U-Net models from their weights first (GPU recommended)
#                                              and expresses the rerun in the module index of outputs/final_cache.json
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}
DEVICE=${DEVICE:-cpu}
TEST=${TEST_ROOT:-9_30_test_set}
OUT=${OUT:-outputs/final_submission.json}
CACHE=outputs/final_cache.json
EXTRA=()
if [ "${1:-}" = "--unet" ]; then
  CACHE=${UNET_CACHE:-outputs/unet_cache_rerun.json}
  rm -f "$CACHE"
  EXTRA=(--ref-cache outputs/final_cache.json)
fi
$PY src/make_final.py --config configs/final.json --test-root "$TEST/test" --test-images "$TEST/test_images.csv" \
    --device "$DEVICE" --cache "$CACHE" ${EXTRA[@]+"${EXTRA[@]}"} --out "$OUT"
if $PY - "$OUT" outputs/final_upload.json <<'PY'
import hashlib, sys
h = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sys.argv[1:]]
print(sys.argv[1], h[0])
print("identical to the final upload" if h[0] == h[1] else "differs from the final upload (sha256 " + h[1][:12] + "...)")
sys.exit(h[0] != h[1])
PY
then :; else $PY src/compare_submission.py "$OUT" outputs/final_upload.json; fi
