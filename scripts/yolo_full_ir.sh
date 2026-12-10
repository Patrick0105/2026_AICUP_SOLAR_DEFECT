#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
.venv/bin/python src/yolo_prep.py --out outputs/yolo --full
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv-yolo/bin/python - <<PY > logs/yolo_train_IR_full.log 2>&1
from ultralytics import YOLO
m = YOLO("yolo11m-seg.pt")
m.train(data="outputs/yolo/IR_full/data.yaml", imgsz=1280, epochs=80, batch=4, device=1, workers=8,
        project="outputs/yolo/runs", name="IR_full", exist_ok=True, patience=25, retina_masks=True, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, overlap_mask=True, mask_ratio=4)
PY
echo "train IR_full exit $?"
R=runs/segment/outputs/yolo/runs
.venv-yolo/bin/python src/yolo_test_quads.py --eo-weights $R/EO2/weights/best.pt --ir-weights $R/IR_full/weights/best.pt \
    --device 1 --out-dir outputs/yolo/test_full
mv outputs/yolo/test_full/yolo_quads_test_raw.json outputs/ir/yolo_quads_test_raw_full.json
echo "YOLO full best: test instances -> outputs/ir/yolo_quads_test_raw_full.json"
