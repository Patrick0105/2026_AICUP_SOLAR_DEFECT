#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python; Y=.venv-yolo/bin/python; H=$1; G=${2:-0}; W=$(pwd -P)
T=${T:-}; D=outputs/yolo/IR_obb_pseudo_$H; N=IR_obb_pseudo${T}_$H; R=runs/obb/outputs/yolo/runs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ ! -f $D/data.yaml ]; then
  mkdir -p $D/images/train $D/labels/train $D/images/val $D/labels/val
  for s in train val; do
    for f in outputs/yolo/IR_obb_full/images/$s/*.jpg; do ln -sf "$W/$f" $D/images/$s/; done
    cp outputs/yolo/IR_obb_full/labels/$s/*.txt $D/labels/$s/
  done
  while read -r s; do
    [ -n "$s" ] || continue
    ln -sf "$W/test_set/test/IR/image/$s.jpg" $D/images/train/pseudo_$s.jpg
  done < pseudo/$H.txt
  $P - "$H" "$D" <<'PY'
import os, sys, cv2, numpy as np
h, d = sys.argv[1], sys.argv[2]
n = 0
for s in open(f"pseudo/{h}.txt").read().split():
    img = cv2.imread(f"test_set/test/IR/image/{s}.jpg"); H, W = img.shape[:2]
    out = []
    for line in open(f"pseudo/{h}/{s}.txt").read().split("\n"):
        v = line.split()
        if len(v) < 7:
            continue
        p = np.float32(v[1:]).reshape(-1, 2) * [W, H]
        box = cv2.boxPoints(cv2.minAreaRect(p)) / [W, H]
        out.append("0 " + " ".join(f"{min(max(float(x), 0.0), 1.0):.6f}" for x in box.ravel()))
    open(os.path.join(d, "labels/train", f"pseudo_{s}.txt"), "w").write("\n".join(out) + ("\n" if out else ""))
    n += 1
print("pseudo IR OBB label files:", n)
PY
  printf "path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: module\n" "$W/$D" > $D/data.yaml
  echo "dataset $D: $(ls $D/images/train | wc -l) training frames ($(grep -c . pseudo/$H.txt) pseudo-labelled)"
fi
CUDA_VISIBLE_DEVICES=$G $Y - <<PY >> logs/yolo_train_$N.log 2>&1
import os
from ultralytics import YOLO
C = "$R/$N/results.csv"; L = "$R/$N/weights/last.pt"
if not (os.path.exists(C) and sum(1 for _ in open(C)) > 60):
    m = YOLO(L if os.path.exists(L) else "yolo11l-obb.pt")
    m.train(data="$D/data.yaml", imgsz=1280, epochs=60, batch=4, device=0, workers=${WORKERS:-5}, project="outputs/yolo/runs",
            name="$N", exist_ok=True, patience=25, plots=False, resume=os.path.exists(L), seed=${SEED:-0},
            degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10)
os._exit(0)
PY
WT=$R/$N/weights/last.pt
[ -f "$WT" ] || { echo "no weights at $WT"; exit 1; }
for f in "" h v hv; do
  CUDA_VISIBLE_DEVICES=$G $Y src/yolo_obb_infer.py --mod IR --weights $WT --frames test --test-root test_set --device 0 ${f:+--flip $f} \
    --out outputs/ir/yolo_obb_test_IR_pseudo${T}_$H${f:+_$f}.json >> logs/yolo_train_$N.log 2>&1
done
for f in "" h v hv; do
  o=outputs/ir/yolo_obb_test_IR_pseudo${T}_$H${f:+_$f}.json; [ -s "$o" ] && [ "$o" -nt "$WT" ] || { echo "missing test dump $o"; exit 1; }
done
echo "pseudo $N done"
