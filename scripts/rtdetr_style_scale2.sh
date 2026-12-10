#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
S=$1; G=${2:-0}; SEED=${3:-0}; T=${TAG:-}; N=IR_rtdetr${T}_style$S; PY=${PY:-.venv-yolo/bin/python}
C=${CACHE:-outputs/ir/flat/cache_new_ir.json}; R=${ROOT:-outputs/ir/style/new_ir}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs outputs/ir/style
W=runs/detect/outputs/yolo/runs/$N/weights/best.pt
L=logs/yolo_train_rtdetr${T}_style$S.log
if [ ! -f $W ] || ! grep -q "epochs completed" $L 2>/dev/null; then
  CUDA_VISIBLE_DEVICES=$G $PY src/yolo_style_train.py --rtdetr --data outputs/yolo/IR_full/data.yaml --seed $SEED --name $N --device 0 \
    --imgsz $S --batch ${BATCH:-4} --workers ${WORKERS:-3} ${WEIGHTS:+--weights $WEIGHTS} ${ADAMW:+--adamw} --resume >> $L 2>&1
fi
[ -f $W ] || { echo "rtdetr_style $S: no weights ($W)"; exit 1; }
sleep 20
for f in "" h v hv; do
  CUDA_VISIBLE_DEVICES=$G $PY src/rtdetr_infer.py --weights $W --frames test --test-root $R --cache $C --device 0 --imgsz $S ${f:+--flip $f} \
    --out outputs/ir/style/rtdetr$T$S${f:+_$f}.json 2>&1 | tail -1
done
for f in "" _h _v _hv; do [ -s outputs/ir/style/rtdetr$T$S$f.json ] || { echo "missing test pass rtdetr$T$S$f"; exit 1; }; done
echo "rtdetr$T style $S done"
