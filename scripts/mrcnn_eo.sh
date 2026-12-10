#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python
export MRCNN_ARCH=${1:?v1|v2} MRCNN_SCALE=1 MRCNN_COLOR=1 MRCNN_MIN=1024 MRCNN_MAX=1920; G=${2:?gpu}; M=${3:-110}
N=mrcnn_eo_$MRCNN_ARCH${4:-}
CUDA_VISIBLE_DEVICES=$G $P src/mrcnn.py train outputs/yolo/EO_tiles_full train outputs/models/${N}_full.pt $M > logs/${N}.log 2>&1
sleep 30
CUDA_VISIBLE_DEVICES=$G $P src/mrcnn.py dump outputs/models/${N}_full.pt "test_set/test/EO/image/*.jpg" outputs/ir/${N}_quads_test_EO.json test/EO/image/ >> logs/${N}.log 2>&1
echo "$N exit $?"; grep -E "MRCNN" logs/${N}.log | tail -2
