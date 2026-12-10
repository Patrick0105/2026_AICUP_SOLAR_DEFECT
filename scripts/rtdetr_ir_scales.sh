#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; G=$1; R=runs/detect/runs/detect/outputs/yolo/runs
for S in 1152 1408; do for f in "" h v hv; do
  CUDA_VISIBLE_DEVICES=$G $Y src/rtdetr_infer.py --weights $R/IR_rtdetr_l_g1/weights/best.pt --frames heldout --held 1 \
    --imgsz $S --device 0 ${f:+--flip $f} --out outputs/ir/rtdetr/heldout_g1_s$S${f:+_$f}.json 2>&1 | tail -1
  CUDA_VISIBLE_DEVICES=$G $Y src/rtdetr_infer.py --weights $R/IR_rtdetr_l_full/weights/best.pt --frames test --test-root test_set \
    --imgsz $S --device 0 ${f:+--flip $f} --out outputs/ir/rtdetr/test_s$S${f:+_$f}.json 2>&1 | tail -1
done; done
echo "rtdetr ir scales done"
