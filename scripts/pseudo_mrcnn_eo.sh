#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python; H=$1; G=${2:-0}; M=${3:-110}; N=mrcnn_eo_v2_pseudo${T:-}_$H; D=outputs/yolo/EO_pseudo_$H; W=$(pwd -P)
export MRCNN_ARCH=v2 MRCNN_SCALE=1 MRCNN_COLOR=1 MRCNN_MIN=1024 MRCNN_MAX=1920
if [ ! -d $D/images/train ]; then
  mkdir -p $D/images/train $D/labels/train $D/images/val $D/labels/val
  for s in train val; do
    for f in outputs/yolo/EO_tiles_full/images/$s/*.jpg; do ln -sf "$W/$f" $D/images/$s/; done
    cp outputs/yolo/EO_tiles_full/labels/$s/*.txt $D/labels/$s/
  done
  for f in pseudo_eo/$H/images/*.jpg; do ln -sf "$W/$f" $D/images/train/; done
  cp pseudo_eo/$H/labels/*.txt $D/labels/train/
  echo "dataset $D: $(ls $D/images/train | wc -l) training tiles ($(ls pseudo_eo/$H/images | wc -l) pseudo-labelled)"
fi
CUDA_VISIBLE_DEVICES=$G $P src/mrcnn.py train $D train outputs/models/$N.pt $M > logs/$N.log 2>&1
C=$?; echo "train exit $C"; [ $C -eq 0 ] || exit $C
sleep 30
CUDA_VISIBLE_DEVICES=$G $P src/mrcnn.py dump outputs/models/$N.pt "test_set/test/EO/image/*.jpg" outputs/ir/${N}_quads_test_EO.json test/EO/image/ >> logs/$N.log 2>&1
o=outputs/ir/${N}_quads_test_EO.json
[ -s "$o" ] && [ "$o" -nt outputs/models/$N.pt ] || { echo "missing test dump $o"; exit 1; }
echo "pseudo $N done"
