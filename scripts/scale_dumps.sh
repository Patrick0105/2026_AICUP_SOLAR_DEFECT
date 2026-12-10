#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Y=.venv-yolo/bin/python; RS=runs/segment/outputs/yolo/runs; RO=runs/obb/outputs/yolo/runs; G=$1
mkdir -p outputs/ir/scale
case "$2" in
  yolo-ir) for N in IR_11l_full IR_11l_full_s1 IR_11l_full_s2 IR_11l_full_s3 IR_11l_full_s4 IR_11l_full_s5 IR_11l_full_s6 IR_11m_full_s1; do
      W=$RS/$N/weights/last.pt; [ -f $W ] || W=$RS/$N/weights/best.pt
      for S in 1152 1408; do
        CUDA_VISIBLE_DEVICES=$G $Y src/yolo_test_quads.py --mods IR --eo-weights x --ir-weights $W --device 0 --imgsz $S \
          --test-root test_set --out-dir outputs/ir/scale --raw-only --raw-name raw_${N}_s$S.json 2>&1 | tail -1
      done; done ;;
  obb-ir) for n in IR_obb_full IR_obb_full_s1 IR_obb_full_s2 IR_obb_full_s3; do for S in 1152 1408; do
      $Y src/yolo_obb_infer.py --mod IR --weights $RO/$n/weights/last.pt --frames test --test-root test_set --device $G \
        --imgsz $S --out outputs/ir/scale/obb_${n}_s$S.json 2>&1 | tail -1; done; done ;;
  mrcnn-ir) for m in v1_full:v1 v1_s2_full:v1 v2_s2_full:v2; do w=${m%%:*}; a=${m##*:}
      for S in 1.8:922:1152 2.2:1126:1408; do s=${S%%:*}; r=${S#*:}; mn=${r%%:*}; mx=${r##*:}
        MRCNN_ARCH=$a MRCNN_SCALE=$s MRCNN_MIN=$mn MRCNN_MAX=$mx CUDA_VISIBLE_DEVICES=$G .venv/bin/python src/mrcnn.py dump \
          outputs/models/mrcnn_$w.pt "test_set/test/IR/image/*.jpg" outputs/ir/scale/mrcnn_${w}_s$s.json test/IR/image/ 2>&1 | tail -1
      done; done ;;
  obb-eo) for n in EO_obb_full EO_obb_full_s1 EO_obb_full_s2 EO_obb_full_s3; do for S in 896 1152; do
      $Y src/yolo_obb_infer.py --mod EO --weights $RO/$n/weights/last.pt --frames test --test-root test_set --device $G \
        --eo-imgsz $S --out outputs/ir/scale/obb_${n}_s$S.json 2>&1 | tail -1; done; done ;;
  mrcnn-eo) for m in v1_full:v1 v2_full:v2 v1_s2_full:v1 v2_s2_full:v2 v1_s3_full:v1 v2_s3_full:v2; do w=${m%%:*}; a=${m##*:}
      for S in 0.85:918:1632 1.05:1134:2016; do s=${S%%:*}; r=${S#*:}; mn=${r%%:*}; mx=${r##*:}
        MRCNN_ARCH=$a MRCNN_SCALE=1 MRCNN_COLOR=1 MRCNN_MIN=$mn MRCNN_MAX=$mx CUDA_VISIBLE_DEVICES=$G .venv/bin/python src/mrcnn.py dump \
          outputs/models/mrcnn_eo_$w.pt "test_set/test/EO/image/*.jpg" outputs/ir/scale/mrcnn_eo_${w}_s$s.json test/EO/image/ 2>&1 | tail -1
      done; done ;;
esac
echo "scale dumps $2 done"
