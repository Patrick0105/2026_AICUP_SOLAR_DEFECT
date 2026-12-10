#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
N=$1; G=$2; shift 2; PY=${PY:-.venv-yolo/bin/python}; O=outputs/models/$N
C=${CACHE:-outputs/ir/flat/cache_new_ir.json}; R=${ROOT:-outputs/ir/style/new_ir}
[ -d $O/final ] || { echo "dfine_tta: no model $O/final"; exit 1; }
for S in "$@"; do
  for f in "" h v hv; do
    CUDA_VISIBLE_DEVICES=$G $PY src/dfine_train.py infer --weights $O/final --imgsz $S ${f:+--flip $f} ${COLOUR:+--colour} \
      --test-root $R --cache $C --out outputs/ir/style/${N}_s$S${f:+_$f}.json 2>&1 | tail -1
  done
  for f in "" _h _v _hv; do [ -s outputs/ir/style/${N}_s$S$f.json ] || { echo "missing outputs/ir/style/${N}_s$S$f.json"; exit 1; }; done
done
echo "dfine_tta $N done"
