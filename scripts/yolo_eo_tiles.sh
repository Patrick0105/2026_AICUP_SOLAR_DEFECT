#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python; Y=.venv-yolo/bin/python
M=${MODEL:-yolo11m-seg.pt}; T=${TAG:-}
[ -f outputs/yolo/EO_tiles_f1/data.yaml ] || $P src/yolo_prep_tiles.py --held 1 --name EO_tiles_f1
[ -f outputs/yolo/EO_tiles_full/data.yaml ] || $P src/yolo_prep_tiles.py --held 1 --full --name EO_tiles_full
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
train() {
  $Y - <<PY > "logs/yolo_train_$1$T.log" 2>&1
from ultralytics import YOLO
m = YOLO("$M")
m.train(data="outputs/yolo/$1/data.yaml", imgsz=1024, epochs=${EPOCHS:-40}, batch=2, device=$2, workers=8,
        project="outputs/yolo/runs", name="$1$T", exist_ok=True, patience=20, retina_masks=True, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=8, overlap_mask=True, mask_ratio=4)
PY
  echo "train $1$T exit $?"
}
R=runs/segment/outputs/yolo/runs
( train EO_tiles_f1 0 && $Y src/yolo_tiles_infer.py --weights $R/EO_tiles_f1$T/weights/best.pt --frames heldout --device 0 \
    --out outputs/yolo/val_quads_EO_tiles$T.json && \
  $P src/yolo_compare.py --mod EO --device cuda:0 --yolo outputs/yolo/val_quads_EO_tiles$T.json \
    --out outputs/yolo/compare_EO_tiles$T.json > logs/yolo_compare_EO_tiles$T.log 2>&1; \
  grep -E "^EO (unet|lines|yolo |avg\(lines\)|avg4\(lines\))|best:" logs/yolo_compare_EO_tiles$T.log ) & A=$!
( train EO_tiles_full 1 && $Y src/yolo_tiles_infer.py --weights $R/EO_tiles_full$T/weights/last.pt --frames test \
    --test-root test_set --device 1 --out outputs/ir/yolo_quads_test_EO_tiles$T.json ) & B=$!
wait $A; wait $B
