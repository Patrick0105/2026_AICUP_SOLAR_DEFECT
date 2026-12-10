#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
H=$1; G=${2:-0}; M=${M:-11l}; IMGSZ=${IMGSZ:-1280}; N=IR_${M}_pseudo_$H; PS=${PS:-pseudo}; D=outputs/yolo/IR_pseudo${DS:-}${GREY:+_grey}_$H; W=$(pwd -P)
Y=.venv-yolo/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ ! -f $D/data.yaml ]; then
  mkdir -p $D/images/train $D/labels/train $D/images/val $D/labels/val
  for s in train val; do
    for f in outputs/yolo/IR_full/images/$s/*.jpg; do ln -sf "$W/$f" $D/images/$s/; done
    cp outputs/yolo/IR_full/labels/$s/*.txt $D/labels/$s/
  done
  while read -r s; do
    [ -n "$s" ] || continue
    if [ -n "${GREY:-}" ]; then
      $Y -c "import cv2, sys; cv2.imwrite(sys.argv[2], cv2.cvtColor(cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR))" \
        "$W/test_set/test/IR/image/$s.jpg" $D/images/train/pseudo_$s.png
    else
      ln -sf "$W/test_set/test/IR/image/$s.jpg" $D/images/train/pseudo_$s.jpg
    fi
    cp $PS/$H/$s.txt $D/labels/train/pseudo_$s.txt
  done < $PS/$H.txt
  printf "path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: module\n" "$W/$D" > $D/data.yaml
  echo "dataset $D: $(ls $D/images/train | wc -l) training frames ($(grep -c . $PS/$H.txt) pseudo-labelled)"
fi
[ -z "${DATA_ONLY:-}" ] || exit 0
CUDA_VISIBLE_DEVICES=$G $Y src/yolo_style_train.py --data $D/data.yaml --seed ${SEED:-0} --name $N --device 0 --weights ${WEIGHTS:-yolo11l-seg.pt} \
  --batch ${BATCH:-2} --workers ${WORKERS:-5} --p ${P:-0} ${P:+--no-style-pseudo} --imgsz $IMGSZ ${DETECT:+--detect} --resume >> logs/yolo_train_$N.log 2>&1
C=$?; echo "train exit $C"; [ $C -eq 0 ] || exit $C
TASK=segment; [ -z "${DETECT:-}" ] || TASK=detect
WT=runs/$TASK/outputs/yolo/runs/$N/weights/last.pt
T="src/yolo_test_quads.py --mods IR --eo-weights x --ir-weights $WT --device 0 --test-root test_set --raw-only ${DETECT:+--boxes}"
if [ "$IMGSZ" = 1280 ]; then SC="1152 1408"; else SC="$(( IMGSZ * 9 / 320 * 32 )) $(( IMGSZ * 11 / 320 * 32 ))"; fi
CUDA_VISIBLE_DEVICES=$G $Y $T --imgsz $IMGSZ --out-dir outputs/ir --raw-name "yolo_quads_test_raw_${M}_pseudo_$H.json" 2>&1 | tail -1
for F in h v hv; do
  CUDA_VISIBLE_DEVICES=$G $Y $T --imgsz $IMGSZ --flip $F --out-dir outputs/ir/flip --raw-name "raw_${N}_$F.json" 2>&1 | tail -1
done
for I in $SC; do
  CUDA_VISIBLE_DEVICES=$G $Y $T --imgsz $I --out-dir outputs/ir/scale --raw-name "raw_${N}_s$I.json" 2>&1 | tail -1
done
for o in outputs/ir/yolo_quads_test_raw_${M}_pseudo_$H.json outputs/ir/flip/raw_${N}_{h,v,hv}.json $(for I in $SC; do echo outputs/ir/scale/raw_${N}_s$I.json; done); do
  [ -s "$o" ] && [ "$o" -nt "$WT" ] || { echo "missing test dump $o"; exit 1; }
done
echo "pseudo $N done"
