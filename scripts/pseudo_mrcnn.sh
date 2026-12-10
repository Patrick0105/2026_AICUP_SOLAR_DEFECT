#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python; H=$1; G=${2:-0}; M=${3:-110}; N=mrcnn_v2_pseudo_$H
CUDA_VISIBLE_DEVICES=$G MRCNN_ARCH=v2 $P src/mrcnn.py train outputs/yolo/IR_pseudo_$H train outputs/models/$N.pt $M > logs/$N.log 2>&1
C=$?; echo "train exit $C"; [ $C -eq 0 ] || exit $C
sleep 30
CUDA_VISIBLE_DEVICES=$G MRCNN_ARCH=v2 $P src/mrcnn.py dump outputs/models/$N.pt "test_set/test/IR/image/*.jpg" outputs/ir/${N}_quads_test_IR.json test/IR/image/ >> logs/$N.log 2>&1
echo "pseudo $N done"
