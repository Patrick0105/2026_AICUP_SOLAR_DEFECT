#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K=style; [ "${P:-}" = 0 ] && K=plain
G=$1; S=$2; M=${3:-11l}; N=IR_${M}_${K}_s$S
mkdir -p logs outputs/ir/flip outputs/ir/scale
CUDA_VISIBLE_DEVICES=$G $Y src/yolo_style_train.py --seed "$S" --name "$N" --device 0 ${4:+--weights $4} ${BATCH:+--batch $BATCH} ${WORKERS:+--workers $WORKERS} ${P:+--p $P} --resume >> "logs/yolo_train_$N.log" 2>&1
C=$?; echo "train exit $C"; [ $C -eq 0 ] || exit $C
W=runs/segment/outputs/yolo/runs/$N/weights/last.pt
T="src/yolo_test_quads.py --mods IR --eo-weights x --ir-weights $W --device 0 --test-root test_set --raw-only"
CUDA_VISIBLE_DEVICES=$G $Y $T --out-dir outputs/ir --raw-name "yolo_quads_test_raw_${M}_${K}_s$S.json" 2>&1 | tail -1
for F in h v hv; do
  CUDA_VISIBLE_DEVICES=$G $Y $T --flip $F --out-dir outputs/ir/flip --raw-name "raw_${N}_$F.json" 2>&1 | tail -1
done
for I in 1152 1408; do
  CUDA_VISIBLE_DEVICES=$G $Y $T --imgsz $I --out-dir outputs/ir/scale --raw-name "raw_${N}_s$I.json" 2>&1 | tail -1
done
echo "$K $N done"
