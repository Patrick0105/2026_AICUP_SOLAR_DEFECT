#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python
export MRCNN_ARCH=${1:?v1|v2}; G=${2:?gpu}; T=${3:?tag}; M=${4:-110}
N=mrcnn_${MRCNN_ARCH}_$T
CUDA_VISIBLE_DEVICES=$G $P src/mrcnn.py train outputs/yolo/IR_full train outputs/models/${N}_full.pt $M > logs/${N}_full.log 2>&1
sleep 30
CUDA_VISIBLE_DEVICES=$G $P src/mrcnn.py dump outputs/models/${N}_full.pt "test_set/test/IR/image/*.jpg" outputs/ir/${N}_quads_test_IR.json test/IR/image/ >> logs/${N}_full.log 2>&1
echo "$N exit $?"; grep -E "MRCNN" logs/${N}_full.log | tail -2
