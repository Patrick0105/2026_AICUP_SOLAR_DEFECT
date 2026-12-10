#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=${1:-0}
$Y - <<PY > logs/yolo_train_IR_11l_full_s1.log 2>&1
from ultralytics import YOLO
m = YOLO("yolo11l-seg.pt")
m.train(data="outputs/yolo/IR_full/data.yaml", imgsz=1280, epochs=60, batch=2, device=$D, workers=8, seed=1,
        project="outputs/yolo/runs", name="IR_11l_full_s1", exist_ok=True, patience=25, retina_masks=True, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, overlap_mask=True, mask_ratio=4)
PY
echo "train exit $?"
R=runs/segment/outputs/yolo/runs
$Y src/yolo_test_quads.py --eo-weights $R/EO2/weights/best.pt --ir-weights $R/IR_11l_full_s1/weights/last.pt --mods IR \
  --device $D --out-dir outputs/yolo/test_11l_s1 > logs/yolo_test_IR_11l_full_s1.log 2>&1 && \
mv outputs/yolo/test_11l_s1/yolo_quads_test_raw.json outputs/ir/yolo_quads_test_raw_11l_s1.json
echo "test instances exit $?"
