#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; G=$1; V=$2
DATA=outputs/yolo/IR_mod_g1/data.yaml; [ "$V" = full ] && DATA=outputs/yolo/IR_full/data.yaml
M=${RTDETR:-l}; SUF=; [ "$M" != l ] && SUF=_$M
OPT=""; if [ "${ADAMW:-}" = 1 ]; then OPT='optimizer="AdamW", lr0=1e-4, lrf=0.1,'; SUF=${SUF}_a; fi
NAME=IR_rtdetr_${M}${SUF#_$M}_$V
CUDA_VISIBLE_DEVICES=$G $Y - <<EOF
from ultralytics import RTDETR
m = RTDETR("rtdetr-$M.pt")
m.train(data="$DATA", imgsz=1280, epochs=80, batch=2, device=0, workers=4, project="runs/detect/outputs/yolo/runs",
        name="$NAME", exist_ok=True, plots=False, verbose=False, $OPT)
EOF
W=runs/detect/runs/detect/outputs/yolo/runs/$NAME/weights/best.pt
mkdir -p outputs/ir/rtdetr
if [ "$V" = g1 ]; then
  for f in "" h v hv; do
    CUDA_VISIBLE_DEVICES=$G $Y src/rtdetr_infer.py --weights $W --frames heldout --held 1 --device 0 ${f:+--flip $f} \
      --out outputs/ir/rtdetr/heldout_g1$SUF${f:+_$f}.json 2>&1 | tail -1
  done
else
  for f in "" h v hv; do
    CUDA_VISIBLE_DEVICES=$G $Y src/rtdetr_infer.py --weights $W --frames test --test-root test_set --device 0 ${f:+--flip $f} \
      --out outputs/ir/rtdetr/test$SUF${f:+_$f}.json 2>&1 | tail -1
  done
fi
echo "rtdetr $V done"
