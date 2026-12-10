#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
N=$1; G=${2:-0}; S=${3:-1280}; PY=${PY:-.venv-yolo/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
for f in "" h v hv; do
  o=outputs/ir/style/old_$N${f:+_$f}.json
  CUDA_VISIBLE_DEVICES=$G $PY src/dfine_train.py infer --weights outputs/models/$N/final --imgsz $S ${f:+--flip $f} --mod IR \
    --cache ${CACHE:-outputs/ir/old_ir_keys.json} --test-root ${ROOT:-test_set} --out $o 2>&1 | tail -1
  [ -s $o ] || { echo "missing $o"; exit 1; }
done
echo "old $N done"
