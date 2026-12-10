#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; R=runs/segment/outputs/yolo/runs; H=$1; G=${2:-0}; SRC=${SRC:-pseudo_eo}; D=outputs/yolo/EO_pseudo${DS:-}_$H; W=$(pwd -P)
M=${M:-yolo11l-seg.pt}; T=${T:-11l}; N=EO_tiles_${T}_pseudo_$H
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ ! -d $D/images/train ]; then
  mkdir -p $D/images/train $D/labels/train $D/images/val $D/labels/val
  for s in train val; do
    for f in outputs/yolo/EO_tiles_full/images/$s/*.jpg; do ln -sf "$W/$f" $D/images/$s/; done
    cp outputs/yolo/EO_tiles_full/labels/$s/*.txt $D/labels/$s/
  done
  for f in $SRC/$H/images/*.jpg; do ln -sf "$(readlink -f "$f")" $D/images/train/; done
  cp $SRC/$H/labels/*.txt $D/labels/train/
fi
[ -f $D/data.yaml ] || printf "path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: module\n" "$W/$D" > $D/data.yaml
CUDA_VISIBLE_DEVICES=$G $Y - <<PY >> logs/yolo_train_$N.log 2>&1
import os
from ultralytics import YOLO
L = "$R/$N/weights/last.pt"; C = "$R/$N/results.csv"
if not (os.path.exists(C) and sum(1 for _ in open(C)) > 40):
    m = YOLO(L if os.path.exists(L) else "$M")
    m.train(data="$D/data.yaml", imgsz=1024, epochs=40, batch=${BATCH:-2}, device=0, workers=${WORKERS:-5}, seed=${SEED:-0},
            project="outputs/yolo/runs", name="$N", exist_ok=True, patience=20, retina_masks=True, plots=False, resume=os.path.exists(L),
            degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=8, overlap_mask=True, mask_ratio=4)
os._exit(0)
PY
[ -f $R/$N/weights/last.pt ] || { echo "no weights"; exit 1; }
for f in "" h v hv; do
  CUDA_VISIBLE_DEVICES=$G $Y src/yolo_tiles_infer.py --weights $R/$N/weights/last.pt --frames test --test-root test_set --device 0 \
    ${f:+--flip $f} --out outputs/ir/yolo_quads_test_EO_tiles_${T}_pseudo_$H${f:+_$f}.json >> logs/yolo_train_$N.log 2>&1
done
for f in "" h v hv; do
  o=outputs/ir/yolo_quads_test_EO_tiles_${T}_pseudo_$H${f:+_$f}.json
  [ -s "$o" ] && [ "$o" -nt "$R/$N/weights/last.pt" ] || { echo "missing test dump $o"; exit 1; }
done
echo "pseudo $N done"
