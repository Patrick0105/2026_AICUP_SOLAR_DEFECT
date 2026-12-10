#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python; Y=.venv-yolo/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODE=${1:?usage: yolo_ir1920.sh g1|full <gpu>}; D=${2:-0}; S=${IMGSZ:-1600}
DATA=$([ "$MODE" = g1 ] && echo IR_mod_g1 || echo IR_full); NAME=IR_11l_${S}_$MODE
$Y - <<PY > "logs/yolo_train_$NAME.log" 2>&1
from ultralytics import YOLO
m = YOLO("yolo11l-seg.pt")
m.train(data="outputs/yolo/$DATA/data.yaml", imgsz=$S, epochs=60, batch=1, device=$D, workers=8,
        project="outputs/yolo/runs", name="$NAME", exist_ok=True, patience=25, retina_masks=True, plots=False,
        degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, overlap_mask=True, mask_ratio=4)
PY
echo "train $NAME exit $?"
R=runs/segment/outputs/yolo/runs
if [ "$MODE" = g1 ]; then
  $Y src/yolo_hot_eval.py --weights $R/$NAME/weights/best.pt --data outputs/yolo/IR_mod_g1 --imgsz $S --device $D \
    --out outputs/yolo/l11_${S}_g1_val.json > logs/yolo_eval_$NAME.log 2>&1 && \
  $P src/rect_avg_check.py --device cuda:$D --dumps y$S=outputs/yolo/l11_${S}_g1_val.json > logs/yolo_ir${S}_avg.log 2>&1
  echo "check exit $?"; head -12 logs/yolo_ir${S}_avg.log; tail -1 logs/yolo_ir${S}_avg.log
else
  $Y src/yolo_test_quads.py --eo-weights $R/EO2/weights/best.pt --ir-weights $R/$NAME/weights/last.pt --imgsz $S \
    --mods IR --device $D --out-dir outputs/yolo/test_11l_$S > logs/yolo_test_$NAME.log 2>&1 && \
  mv outputs/yolo/test_11l_$S/yolo_quads_test_raw.json outputs/ir/yolo_quads_test_raw_11l_$S.json
  echo "test instances exit $?"
fi
