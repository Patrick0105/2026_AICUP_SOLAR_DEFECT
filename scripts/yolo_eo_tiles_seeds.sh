#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; R=runs/segment/outputs/yolo/runs; G=$1; shift
M=${MODEL:-yolo11l-seg.pt}; T=${TAG:-11l}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for S in "$@"; do
  N=EO_tiles_full_${T}_s$S
  $Y - <<PY >> logs/yolo_train_$N.log 2>&1
import os
from ultralytics import YOLO
L = "$R/$N/weights/last.pt"; C = "$R/$N/results.csv"
# a finished run's last.pt is stripped and would start over; the image's UCX crashes at interpreter exit, after the work
if not (os.path.exists(C) and sum(1 for _ in open(C)) > 40):
    m = YOLO(L if os.path.exists(L) else "$M")
    m.train(data="outputs/yolo/EO_tiles_full/data.yaml", imgsz=1024, epochs=40, batch=${BATCH:-2}, device=$G, workers=${WORKERS:-8}, seed=$S,
            project="outputs/yolo/runs", name="$N", exist_ok=True, patience=20, retina_masks=True, plots=False, resume=os.path.exists(L),
            degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=8, overlap_mask=True, mask_ratio=4)
os._exit(0)
PY
  $Y src/yolo_tiles_infer.py --weights $R/$N/weights/last.pt --frames test --test-root test_set --device $G \
    --out outputs/ir/yolo_quads_test_EO_tiles_${T}_s$S.json >> logs/yolo_train_$N.log 2>&1
  echo "$N exit $?"
done
