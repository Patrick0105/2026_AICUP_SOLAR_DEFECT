#!/usr/bin/env bash
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; R=runs/segment/outputs/yolo/runs; G=$1; shift
mkdir -p outputs/ir/flip
for N in "$@"; do
  W=$R/$N/weights/last.pt; [ -f $W ] || W=$R/$N/weights/best.pt
  for f in h v hv; do
    CUDA_VISIBLE_DEVICES=$G $Y src/yolo_test_quads.py --mods IR --eo-weights x --ir-weights $W --device 0 \
      --out-dir outputs/ir/flip --flip $f --raw-name raw_${N}_$f.json 2>&1 | tail -1
  done
done
