#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python
R=runs/segment/outputs/yolo/runs
cp $R/EO/weights/best.pt $R/EO/weights/best_ep17.pt; cp $R/EO/weights/last.pt $R/EO/weights/last_ep17.pt
$Y src/yolo_eval.py --mod EO --weights $R/EO/weights/best_ep17.pt --device 0 --dump outputs/yolo/val_quads_EO_ep17.json
.venv/bin/python src/yolo_compare.py --mod EO --device cuda:0 --yolo outputs/yolo/val_quads_EO_ep17.json \
    --out outputs/yolo/compare_EO_ep17.json > logs/yolo_compare_EO_ep17.log 2>&1
grep -h -E "best:|Traceback|Error" logs/yolo_compare_EO_ep17.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$Y - <<PY > logs/yolo_train_EO2.log 2>&1
from ultralytics import YOLO
m = YOLO("$R/EO/weights/last_ep17.pt")
m.train(data="outputs/yolo/EO/data.yaml", imgsz=1280, epochs=50, batch=2, device=0, workers=8,
        project="outputs/yolo/runs", name="EO2", exist_ok=True, patience=20, retina_masks=True, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, overlap_mask=True, mask_ratio=4)
PY
echo "train EO2 exit $?"; tr "\r" "\n" < logs/yolo_train_EO2.log | grep -E " all .* [0-9]" | tail -1
$Y src/yolo_eval.py --mod EO --weights $R/EO2/weights/best.pt --device 0
