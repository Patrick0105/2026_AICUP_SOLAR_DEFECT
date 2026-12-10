#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=.venv/bin/python; Y=.venv-yolo/bin/python; RO=runs/obb/outputs/yolo/runs; G=$1
mkdir -p outputs/ir/flip
case "$2" in
  obb-ir) for n in IR_obb_full IR_obb_full_s1 IR_obb_full_s2 IR_obb_full_s3; do for f in h v hv; do
      $Y src/yolo_obb_infer.py --mod IR --weights $RO/$n/weights/last.pt --frames test --test-root test_set --device $G \
        --flip $f --out outputs/ir/flip/obb_${n}_$f.json 2>&1 | tail -1; done; done ;;
  obb-eo) for n in EO_obb_full EO_obb_full_s1 EO_obb_full_s2 EO_obb_full_s3; do for f in h v hv; do
      $Y src/yolo_obb_infer.py --mod EO --weights $RO/$n/weights/last.pt --frames test --test-root test_set --device $G \
        --flip $f --out outputs/ir/flip/obb_${n}_$f.json 2>&1 | tail -1; done; done ;;
  mrcnn-ir) for m in v1_full:v1 v1_s2_full:v1 v2_s2_full:v2; do w=${m%%:*}; a=${m##*:}; for f in h v hv; do
      MRCNN_FLIP=$f MRCNN_ARCH=$a CUDA_VISIBLE_DEVICES=$G $P src/mrcnn.py dump outputs/models/mrcnn_$w.pt \
        "test_set/test/IR/image/*.jpg" outputs/ir/flip/mrcnn_${w}_$f.json test/IR/image/ 2>&1 | tail -1; done; done ;;
  mrcnn-eo) for m in v1_full:v1 v2_full:v2 v1_s2_full:v1 v2_s2_full:v2 v1_s3_full:v1 v2_s3_full:v2; do w=${m%%:*}; a=${m##*:}; for f in h v hv; do
      MRCNN_FLIP=$f MRCNN_ARCH=$a MRCNN_SCALE=1 MRCNN_COLOR=1 MRCNN_MIN=1024 MRCNN_MAX=1920 CUDA_VISIBLE_DEVICES=$G $P src/mrcnn.py dump \
        outputs/models/mrcnn_eo_$w.pt "test_set/test/EO/image/*.jpg" outputs/ir/flip/mrcnn_eo_${w}_$f.json test/EO/image/ 2>&1 | tail -1; done; done ;;
esac
echo "flip dumps $2 done"
