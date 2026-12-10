#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R=runs/segment/outputs/yolo/runs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv-yolo/bin/python - <<PY > logs/yolo_train_IR_full2.log 2>&1
from ultralytics import YOLO
m = YOLO("$R/IR_full/weights/last_ep9.pt")
m.train(data="outputs/yolo/IR_full/data.yaml", imgsz=1280, epochs=70, batch=2, device=1, workers=8,
        project="outputs/yolo/runs", name="IR_full2", exist_ok=True, patience=25, retina_masks=True, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, overlap_mask=True, mask_ratio=4)
PY
echo "train IR_full2 exit $?"; tr "\r" "\n" < logs/yolo_train_IR_full2.log | grep -E " all .* [0-9]" | tail -1
.venv-yolo/bin/python src/yolo_test_quads.py --eo-weights $R/EO2/weights/best.pt --ir-weights $R/IR_full2/weights/last.pt \
    --device 1 --out-dir outputs/yolo/test_full
mv outputs/yolo/test_full/yolo_quads_test_raw.json outputs/ir/yolo_quads_test_raw_full.json
echo "YOLO full best: test instances (last epoch; every frame was in training) -> outputs/ir/yolo_quads_test_raw_full.json"
