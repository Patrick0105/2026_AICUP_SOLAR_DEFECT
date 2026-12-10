#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; G=$1
M=${RTDETR:-l}; SUF=; [ "$M" != l ] && SUF=_$M; [ "${ADAMW:-}" = 1 ] && SUF=${SUF}_a
W=runs/detect/outputs/yolo/runs/EO_rtdetr_${M}${SUF#_$M}_full/weights/best.pt
for S in 896 1152; do for f in "" h v hv; do
  CUDA_VISIBLE_DEVICES=$G $Y src/rtdetr_infer.py --mod EO --imgsz $S --weights $W --frames test --test-root test_set --device 0 \
    ${f:+--flip $f} --out outputs/ir/rtdetr/eo_test${SUF}_s$S${f:+_$f}.json 2>&1 | tail -1
done; done
echo "rtdetr eo scales done"
