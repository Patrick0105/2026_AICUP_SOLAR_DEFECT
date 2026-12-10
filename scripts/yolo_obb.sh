#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python; Y=.venv-yolo/bin/python
$P src/yolo_prep.py --out outputs/yolo --mods IR --obb --folds outputs/folds_groups.json --held-fold 1 --name IR_obb_g1
$P src/yolo_prep.py --out outputs/yolo --mods IR --obb --folds outputs/folds_groups.json --held-fold 1 --full --name IR_obb_full
$P src/yolo_prep_tiles.py --obb --held 1 --name EO_obb_f1
$P src/yolo_prep_tiles.py --obb --held 1 --full --name EO_obb_full
train() {
  $Y - <<PY > "logs/yolo_train_$1.log" 2>&1
from ultralytics import YOLO
m = YOLO("yolo11l-obb.pt")
m.train(data="outputs/yolo/$1/data.yaml", imgsz=$2, epochs=${EPOCHS:-60}, batch=4, device=$3, workers=8,
        project="outputs/yolo/runs", name="$1", exist_ok=True, patience=25, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10)
PY
  echo "train $1 exit $?"
}
R=runs/obb/outputs/yolo/runs
( train IR_obb_g1 1280 0 && $Y src/yolo_obb_infer.py --mod IR --weights $R/IR_obb_g1/weights/best.pt --frames heldout \
    --folds outputs/folds_groups.json --held 1 --device 0 --out outputs/yolo/obb_g1_val_IR.json
  train IR_obb_full 1280 0 && $Y src/yolo_obb_infer.py --mod IR --weights $R/IR_obb_full/weights/last.pt --frames test \
    --test-root test_set --device 0 --out outputs/ir/yolo_obb_test_IR.json ) & A=$!
( train EO_obb_f1 1024 1 && $Y src/yolo_obb_infer.py --mod EO --weights $R/EO_obb_f1/weights/best.pt --frames heldout \
    --held 1 --device 1 --out outputs/yolo/obb_f1_val_EO.json
  train EO_obb_full 1024 1 && $Y src/yolo_obb_infer.py --mod EO --weights $R/EO_obb_full/weights/last.pt --frames test \
    --test-root test_set --device 1 --out outputs/ir/yolo_obb_test_EO.json ) & B=$!
wait $A; wait $B
