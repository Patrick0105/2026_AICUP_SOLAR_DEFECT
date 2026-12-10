#!/usr/bin/env bash
# Download the release assets (model weights, all intermediate dumps) into this folder and unpack them.
#   bash scripts/download_weights.sh            every weights_*.tar
#   bash scripts/download_weights.sh unet       only the assets whose name contains "unet"
#   bash scripts/download_weights.sh dumps      outputs_ir.tar.zst (all test-set inference outputs, ~2 GB)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO=${REPO:-Patrick0105/2026_AICUP_SOLAR_DEFECT}; TAG=${TAG:-v1.0}
URL=https://github.com/$REPO/releases/download/$TAG
mkdir -p downloads
curl -fsSL "$URL/weights_manifest.json" -o downloads/weights_manifest.json
if [ "${1:-}" = "dumps" ]; then
  curl -fL "$URL/outputs_ir.tar.zst" -o downloads/outputs_ir.tar.zst
  zstd -dc downloads/outputs_ir.tar.zst | tar -xf -
  exit 0
fi
for a in $(python3 -c "import json; print(' '.join(sorted({x['asset'] for x in json.load(open('downloads/weights_manifest.json'))})))"); do
  case "$a" in *"${1:-}"*) ;; *) continue ;; esac
  curl -fL "$URL/$a" -o "downloads/$a"
  tar -xf "downloads/$a"
done
python3 - <<'PY'
import hashlib, json, os
bad = 0
for x in json.load(open("downloads/weights_manifest.json")):
    if os.path.exists(x["file"]):
        h = hashlib.sha256(open(x["file"], "rb").read()).hexdigest()
        if h != x["sha256"]:
            bad += 1; print("sha256 mismatch:", x["file"])
print("weights checked;", "all match" if not bad else f"{bad} mismatches")
PY
