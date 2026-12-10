#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; H=$1; G=${2:-0}; D=outputs/yolo/EO_pseudo_$H; W=$(pwd -P); NAME=EO_rtdetr_l_pseudo_$H
if [ ! -d $D/images/train ]; then
  mkdir -p $D/images/train $D/labels/train $D/images/val $D/labels/val
  for s in train val; do
    for f in outputs/yolo/EO_tiles_full/images/$s/*.jpg; do ln -sf "$W/$f" $D/images/$s/; done
    cp outputs/yolo/EO_tiles_full/labels/$s/*.txt $D/labels/$s/
  done
  for f in pseudo_eo/$H/images/*.jpg; do ln -sf "$W/$f" $D/images/train/; done
  cp pseudo_eo/$H/labels/*.txt $D/labels/train/
fi
[ -f $D/data.yaml ] || printf "path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: module\n" "$W/$D" > $D/data.yaml
CUDA_VISIBLE_DEVICES=$G $Y - <<PY
import os
from ultralytics import RTDETR
R = "runs/detect/outputs/yolo/runs/$NAME"; C = R + "/results.csv"
if not (os.path.exists(C) and sum(1 for _ in open(C)) > 60):
    RTDETR("rtdetr-l.pt").train(data="$D/data.yaml", imgsz=1024, epochs=60, batch=4, device=0, workers=4,
                                project="outputs/yolo/runs", name="$NAME", exist_ok=True, plots=False, verbose=False)
os._exit(0)
PY
WT=runs/detect/outputs/yolo/runs/$NAME/weights/best.pt
[ -f "$WT" ] || { echo "no weights at $WT"; exit 1; }
mkdir -p outputs/ir/rtdetr
for f in "" h v hv; do
  CUDA_VISIBLE_DEVICES=$G $Y src/rtdetr_infer.py --mod EO --imgsz 1024 --weights $WT --frames test --test-root test_set \
    --device 0 ${f:+--flip $f} --out outputs/ir/rtdetr/eo_pseudo_$H${f:+_$f}.json 2>&1 | tail -1
done
for f in "" h v hv; do
  o=outputs/ir/rtdetr/eo_pseudo_$H${f:+_$f}.json
  [ -s "$o" ] && [ "$o" -nt "$WT" ] || { echo "missing test dump $o"; exit 1; }
done
echo "pseudo rtdetr eo $H done"
