#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; R=runs/obb/outputs/yolo/runs; G=$1; shift
for S in "$@"; do
  N=IR_obb_full_s$S
  $Y - <<PY > logs/yolo_train_$N.log 2>&1
from ultralytics import YOLO
m = YOLO("yolo11l-obb.pt")
m.train(data="outputs/yolo/IR_obb_full/data.yaml", imgsz=1280, epochs=60, batch=4, device=$G, workers=8, seed=$S,
        project="outputs/yolo/runs", name="$N", exist_ok=True, patience=25, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10)
PY
  $Y src/yolo_obb_infer.py --mod IR --weights $R/$N/weights/last.pt --frames test --test-root test_set --device $G \
    --out outputs/ir/yolo_obb_test_IR_s$S.json >> logs/yolo_train_$N.log 2>&1
  echo "$N exit $?"
done
