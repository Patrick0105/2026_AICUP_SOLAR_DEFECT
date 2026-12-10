#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python
export MRCNN_ARCH=${MRCNN_ARCH:-v1}; A=$MRCNN_ARCH
( CUDA_VISIBLE_DEVICES=0 $P src/mrcnn.py train outputs/yolo/IR_mod_g1 train outputs/models/mrcnn_${A}_g1.pt ${MIN_G1:-90} > logs/mrcnn_${A}_g1.log 2>&1
  CUDA_VISIBLE_DEVICES=0 $P src/mrcnn.py dump outputs/models/mrcnn_${A}_g1.pt "outputs/yolo/IR_mod_g1/images/val/*.jpg" outputs/yolo/mrcnn_${A}_g1_val.json >> logs/mrcnn_${A}_g1.log 2>&1
  $P src/rect_avg_check.py --device cuda:0 --dumps mrcnn=outputs/yolo/mrcnn_g1_val.json --dumps mrcnn_$A=outputs/yolo/mrcnn_${A}_g1_val.json \
    --dumps y11x=outputs/yolo/l11x_g1_val.json > logs/rect_avg_mrcnn_$A.log 2>&1
  echo "held-out exit $?"; head -8 logs/rect_avg_mrcnn_$A.log ) & X=$!
( CUDA_VISIBLE_DEVICES=1 $P src/mrcnn.py train outputs/yolo/IR_full train outputs/models/mrcnn_${A}_full.pt ${MIN_FULL:-110} > logs/mrcnn_${A}_full.log 2>&1
  CUDA_VISIBLE_DEVICES=1 $P src/mrcnn.py dump outputs/models/mrcnn_${A}_full.pt "test_set/test/IR/image/*.jpg" outputs/ir/mrcnn_${A}_quads_test_IR.json test/IR/image/ >> logs/mrcnn_${A}_full.log 2>&1
  echo "full exit $?"; tail -1 logs/mrcnn_${A}_full.log ) & Y=$!
wait $X; wait $Y
