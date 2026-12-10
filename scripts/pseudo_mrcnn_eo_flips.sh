#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python; G=${1:-0}
export MRCNN_ARCH=v2 MRCNN_SCALE=1 MRCNN_COLOR=1 MRCNN_MIN=1024 MRCNN_MAX=1920
mkdir -p outputs/ir/flip
for H in a b; do
  N=mrcnn_eo_v2_pseudo_$H
  for F in h v hv; do
    o=outputs/ir/flip/${N}_$F.json
    [ -s "$o" ] && [ "$o" -nt outputs/models/$N.pt ] && continue
    MRCNN_FLIP=$F CUDA_VISIBLE_DEVICES=$G $P src/mrcnn.py dump outputs/models/$N.pt "test_set/test/EO/image/*.jpg" "$o" test/EO/image/ >> logs/${N}_flips.log 2>&1 || exit 1
  done
done
for H in a b; do for F in h v hv; do
  o=outputs/ir/flip/mrcnn_eo_v2_pseudo_${H}_$F.json; [ -s "$o" ] || { echo "missing test dump $o"; exit 1; }
done; done
echo "mrcnn eo pseudo flips done"
