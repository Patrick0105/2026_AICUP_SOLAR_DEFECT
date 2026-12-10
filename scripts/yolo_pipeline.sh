#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
.venv/bin/python src/yolo_prep.py --out outputs/yolo
Y=.venv-yolo/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
train() {
  $Y - <<PY > "logs/yolo_train_$1.log" 2>&1
from ultralytics import YOLO
m = YOLO("yolo11m-seg.pt")
m.train(data="outputs/yolo/$1/data.yaml", imgsz=1280, epochs=${EPOCHS:-80}, batch=4, device=$2, workers=8,
        project="outputs/yolo/runs", name="$1", exist_ok=True, patience=25, retina_masks=True, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, overlap_mask=True, mask_ratio=4)
PY
  echo "train $1 exit $?"; grep -E "all .* [0-9]" "logs/yolo_train_$1.log" | tail -1
}
( train EO 0 && $Y src/yolo_eval.py --mod EO --weights outputs/yolo/runs/EO/weights/best.pt --device 0 ) & A=$!
( train IR 1 && $Y src/yolo_eval.py --mod IR --weights outputs/yolo/runs/IR/weights/best.pt --device 1 ) & B=$!
wait $A; wait $B
