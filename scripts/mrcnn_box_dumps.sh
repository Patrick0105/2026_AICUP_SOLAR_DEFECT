#!/usr/bin/env bash
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python
for m in v1_full:v1 v1_s2_full:v1 v2_s2_full:v2; do
  w=${m%%:*}; a=${m##*:}
  MRCNN_BOXES=1 MRCNN_ARCH=$a CUDA_VISIBLE_DEVICES=${1:-0} $P src/mrcnn.py dump outputs/models/mrcnn_$w.pt "test_set/test/IR/image/*.jpg" \
    outputs/ir/mrcnn_box_${w}_test_IR.json test/IR/image/ 2>&1 | tail -1
done
