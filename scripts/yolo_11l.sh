#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python; Y=.venv-yolo/bin/python
$P src/yolo_prep.py --out outputs/yolo --mods IR --folds outputs/folds_groups.json --held-fold 1 --name IR_mod_g1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
train() {
  $Y - <<PY > "logs/yolo_train_$1.log" 2>&1
from ultralytics import YOLO
m = YOLO("yolo11l-seg.pt")
m.train(data="outputs/yolo/$2/data.yaml", imgsz=1280, epochs=${EPOCHS:-60}, batch=2, device=$3, workers=8,
        project="outputs/yolo/runs", name="$1", exist_ok=True, patience=25, retina_masks=True, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, overlap_mask=True, mask_ratio=4)
PY
  echo "train $1 exit $?"
}
R=runs/segment/outputs/yolo/runs
( train IR_11l_g1 IR_mod_g1 0 && $Y src/yolo_hot_eval.py --weights $R/IR_11l_g1/weights/best.pt --data outputs/yolo/IR_mod_g1 \
    --device 0 --out outputs/yolo/l11_g1_val.json && \
  $P src/unet_rescale_check.py --yolo outputs/yolo/l11_g1_val.json --device cuda:0 2>&1 | grep -v Warn | tail -6 ) & A=$!
( train IR_11l_full IR_full 1 && $Y src/yolo_test_quads.py --eo-weights $R/EO2/weights/best.pt \
    --ir-weights $R/IR_11l_full/weights/last.pt --device 1 --out-dir outputs/yolo/test_11l && \
  mv outputs/yolo/test_11l/yolo_quads_test_raw.json outputs/ir/yolo_quads_test_raw_11l.json && echo "YOLO 11l best: test instances" ) & B=$!
wait $A; wait $B
