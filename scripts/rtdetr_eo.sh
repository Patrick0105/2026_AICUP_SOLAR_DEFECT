#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; G=$1; V=$2
DATA=outputs/yolo/EO_tiles_f1/data.yaml; [ "$V" = full ] && DATA=outputs/yolo/EO_tiles_full/data.yaml
M=${RTDETR:-l}; SUF=; [ "$M" != l ] && SUF=_$M
OPT=""; if [ "${ADAMW:-}" = 1 ]; then OPT='optimizer="AdamW", lr0=1e-4, weight_decay=1e-4, cos_lr=True,'; SUF=${SUF}_a; fi
NAME=EO_rtdetr_${M}${SUF#_$M}_$V
CUDA_VISIBLE_DEVICES=$G $Y - <<EOF
import os
from ultralytics import RTDETR
R = "runs/detect/outputs/yolo/runs/$NAME"; L = R + "/weights/last.pt"; C = R + "/results.csv"
# a finished run's last.pt is stripped and would start over; the image's UCX crashes at interpreter exit, after the work
if not (os.path.exists(C) and sum(1 for _ in open(C)) > 60):
    m = RTDETR(L if os.path.exists(L) else "rtdetr-$M.pt")
    m.train(data="$DATA", imgsz=1024, epochs=60, batch=${BATCH:-4}, device=0, workers=${WORKERS:-4}, project="outputs/yolo/runs",
            name="$NAME", exist_ok=True, plots=False, verbose=False, resume=os.path.exists(L), $OPT)
os._exit(0)
EOF
W=runs/detect/outputs/yolo/runs/$NAME/weights/best.pt
mkdir -p outputs/ir/rtdetr
for f in "" h v hv; do
  if [ "$V" = f1 ]; then
    CUDA_VISIBLE_DEVICES=$G $Y src/rtdetr_infer.py --mod EO --imgsz 1024 --weights $W --frames heldout --folds outputs/folds.json \
      --held 1 --device 0 ${f:+--flip $f} --out outputs/ir/rtdetr/eo_heldout_f1$SUF${f:+_$f}.json 2>&1 | tail -1
  else
    CUDA_VISIBLE_DEVICES=$G $Y src/rtdetr_infer.py --mod EO --imgsz 1024 --weights $W --frames test --test-root test_set \
      --device 0 ${f:+--flip $f} --out outputs/ir/rtdetr/eo_test$SUF${f:+_$f}.json 2>&1 | tail -1
  fi
done
echo "rtdetr eo $V done"
