#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
KIND=${1:?ir|obb}; D=${2:?gpu}; shift 2
M=${MODEL:-yolo11l-seg.pt}; T=${TAG:-11l}
for S in "$@"; do
  if [ "$KIND" = ir ]; then
    N=IR_${T}_full_s$S
    $Y - <<PY > logs/yolo_train_$N.log 2>&1
from ultralytics import YOLO
m = YOLO("$M")
m.train(data="outputs/yolo/IR_full/data.yaml", imgsz=1280, epochs=60, batch=2, device=$D, workers=8, seed=$S,
        project="outputs/yolo/runs", name="$N", exist_ok=True, patience=25, retina_masks=True, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, overlap_mask=True, mask_ratio=4)
PY
    echo "train $N exit $?"
    $Y src/yolo_test_quads.py --eo-weights runs/segment/outputs/yolo/runs/EO2/weights/best.pt \
      --ir-weights runs/segment/outputs/yolo/runs/$N/weights/last.pt --mods IR --device $D \
      --out-dir outputs/yolo/test_$N > logs/yolo_test_$N.log 2>&1 && \
    mv outputs/yolo/test_$N/yolo_quads_test_raw.json outputs/ir/yolo_quads_test_raw_${T}_s$S.json
    echo "test $N exit $?"
  else
    N=EO_obb_full_s$S
    $Y - <<PY > logs/yolo_train_$N.log 2>&1
from ultralytics import YOLO
m = YOLO("yolo11l-obb.pt")
m.train(data="outputs/yolo/EO_obb_full/data.yaml", imgsz=1024, epochs=60, batch=4, device=$D, workers=8, seed=$S,
        project="outputs/yolo/runs", name="$N", exist_ok=True, patience=25, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10)
PY
    echo "train $N exit $?"
    $Y src/yolo_obb_infer.py --mod EO --weights runs/obb/outputs/yolo/runs/$N/weights/last.pt --frames test \
      --test-root test_set --device $D --out outputs/ir/yolo_obb_test_EO_full_s$S.json > logs/yolo_obb_test_$N.log 2>&1
    echo "test $N exit $?"
  fi
done
