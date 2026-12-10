#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
S=$1; G=${2:-0}; SEED=${3:-0}; N=IR_rtdetr_style$S; PY=${PY:-.venv-yolo/bin/python}
C=${CACHE:-outputs/ir/flat/cache_new_ir.json}; R=${ROOT:-outputs/ir/style/new_ir}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs outputs/ir/style
W=runs/detect/outputs/yolo/runs/$N/weights/best.pt
if [ ! -f $W ] || ! grep -q "epochs completed" logs/yolo_train_rtdetr_style$S.log 2>/dev/null; then
  CUDA_VISIBLE_DEVICES=$G $PY src/yolo_style_train.py --rtdetr --data outputs/yolo/IR_full/data.yaml --seed $SEED --name $N --device 0 \
    --imgsz $S --batch ${BATCH:-4} --workers ${WORKERS:-3} --resume >> logs/yolo_train_rtdetr_style$S.log 2>&1
fi
[ -f $W ] || { echo "rtdetr_style $S: no weights ($W)"; exit 1; }
sleep 20
for f in "" h v hv; do
  CUDA_VISIBLE_DEVICES=$G $PY src/rtdetr_infer.py --weights $W --frames test --test-root $R --cache $C --device 0 --imgsz $S ${f:+--flip $f} \
    --out outputs/ir/style/rtdetr$S${f:+_$f}.json 2>&1 | tail -1
done
for f in "" _h _v _hv; do [ -s outputs/ir/style/rtdetr$S$f.json ] || { echo "missing test pass rtdetr$S$f"; exit 1; }; done
echo "rtdetr_style $S done"
