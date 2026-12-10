#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
N=$1; G=${2:-0}; O=outputs/models/$N; PY=${PY:-.venv-yolo/bin/python}; S=${IMGSZ:-1280}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
mkdir -p logs outputs/ir/style
if [ ! -f $O/final/config.json ]; then
  CUDA_VISIBLE_DEVICES=$G $PY src/dfine_train.py train --model ${MODEL:-ustc-community/dfine-xlarge-obj2coco} \
    --data ${DATA:-outputs/yolo/IR_full} --out $O --imgsz $S --batch ${BATCH:-4} --epochs ${EPOCHS:-60} --workers ${WORKERS:-3} \
    --p ${P:-0.8} ${COLOUR:+--colour} ${SQUARE:+--square} ${LUT:+--lut $LUT} --seed ${SEED:-0} >> logs/yolo_train_$N.log 2>&1
  [ -f $O/final/config.json ] || { echo "$N: training stopped ($(tail -1 $O/results.txt 2>/dev/null | cut -c1-80))"; exit 1; }
fi
for f in "" h v hv; do
  CUDA_VISIBLE_DEVICES=$G $PY src/dfine_train.py infer --weights $O/final --imgsz $S ${f:+--flip $f} ${COLOUR:+--colour} \
    --mod ${MOD:-IR} ${SQUARE:+--square} \
    --cache ${CACHE:-outputs/ir/flat/cache_new_ir.json} --test-root ${ROOT:-outputs/ir/style/new_ir} \
    --out outputs/ir/style/$N${f:+_$f}.json 2>&1 | tail -1
done
for f in "" _h _v _hv; do
  o=outputs/ir/style/$N$f.json
  [ -s $o ] && [ $o -nt $O/final/config.json ] || { echo "missing test pass $o"; exit 1; }
done
echo "$N done"
