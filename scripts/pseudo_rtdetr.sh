#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; H=$1; G=${2:-0}; RT=${RT:-l}; IMGSZ=${IMGSZ:-1280}; TAG=${TAG:-}; NAME=IR_rtdetr_${RT}_pseudo${TAG}_$H
D=outputs/yolo/IR_pseudo${DS:-}_$H
[ -f $D/data.yaml ] || { echo "no dataset $D (scripts/pseudo_ir.sh with DATA_ONLY=1 makes it)"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=$G $Y - >> logs/yolo_train_$NAME.log 2>&1 <<PY
import os
from ultralytics import RTDETR
last = "runs/detect/runs/detect/outputs/yolo/runs/$NAME/weights/last.pt"
if os.path.exists(last):
    RTDETR(last).train(resume=True)
else:
    RTDETR("rtdetr-$RT.pt").train(data="$D/data.yaml", imgsz=$IMGSZ, epochs=${EPOCHS:-80}, batch=${BATCH:-2}, device=0,
        workers=${WORKERS:-4}, project="runs/detect/outputs/yolo/runs", name="$NAME", exist_ok=True, plots=False, verbose=False)
PY
RD=runs/detect/runs/detect/outputs/yolo/runs/$NAME
NE=$(( $(wc -l < $RD/results.csv 2>/dev/null || echo 1) - 1 ))
[ "$NE" -ge "${EPOCHS:-80}" ] || { echo "$NAME stopped at epoch $NE of ${EPOCHS:-80}"; exit 1; }
W=$RD/weights/best.pt
[ -f "$W" ] || { echo "no weights at $W"; exit 1; }
mkdir -p outputs/ir/rtdetr
for f in "" h v hv; do
  CUDA_VISIBLE_DEVICES=$G $Y src/rtdetr_infer.py --weights $W --frames test --test-root test_set --device 0 ${f:+--flip $f} \
    --imgsz $IMGSZ --out outputs/ir/rtdetr/pseudo${TAG}_$H${f:+_$f}.json 2>&1 | tail -1
done
for S in ${SCALES:-}; do
  CUDA_VISIBLE_DEVICES=$G $Y src/rtdetr_infer.py --weights $W --frames test --test-root test_set --device 0 \
    --imgsz $S --out outputs/ir/rtdetr/pseudo${TAG}_${H}_s$S.json 2>&1 | tail -1
done
for o in outputs/ir/rtdetr/pseudo${TAG}_$H.json outputs/ir/rtdetr/pseudo${TAG}_${H}_{h,v,hv}.json; do
  [ -s "$o" ] && [ "$o" -nt "$W" ] || { echo "missing test dump $o"; exit 1; }
done
echo "pseudo rtdetr $H done"
