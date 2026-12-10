#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; R=runs/segment/outputs/yolo/runs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=$1; G=${2:-0}; S=${IMGSZ:-1920}
if [ "$M" = g3 ]; then N=IR_11x${S}_g3; D=outputs/yolo/IR_mod_g3/data.yaml; else N=IR_11x${S}_plain_s0; D=outputs/yolo/IR_full/data.yaml; fi
mkdir -p logs outputs/ir outputs/yolo
CUDA_VISIBLE_DEVICES=$G $Y src/yolo_style_train.py --data $D --seed 0 --name $N --device 0 --weights yolo11x-seg.pt \
  --batch ${BATCH:-1} --workers ${WORKERS:-3} --p 0 --imgsz $S --resume >> logs/yolo_train_$N.log 2>&1
C=$?; echo "train exit $C"; [ $C -eq 0 ] || exit $C
W=$R/$N/weights/last.pt
if [ "$M" = g3 ]; then
  O=outputs/yolo/l11x${S}_g3_val.json
  CUDA_VISIBLE_DEVICES=$G $Y src/yolo_hot_eval.py --weights $W --data outputs/yolo/IR_mod_g3 --imgsz $S --device 0 --out $O \
    >> logs/yolo_train_$N.log 2>&1
else
  O=outputs/ir/yolo_quads_test_raw_11x${S}_plain_s0.json
  CUDA_VISIBLE_DEVICES=$G $Y src/yolo_test_quads.py --mods IR --eo-weights x --ir-weights $W --device 0 --test-root test_set \
    --raw-only --imgsz $S --out-dir outputs/ir --raw-name "$(basename $O)" 2>&1 | tail -1
fi
[ -s $O ] && [ $O -nt $W ] || { echo "missing $O"; exit 1; }
echo "$M $N done"
