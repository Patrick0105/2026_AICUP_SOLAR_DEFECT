#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=outputs/ir; S=$I/scale
for pair in "EO_obb_full:yolo_obb_test_EO" "EO_obb_full_s1:yolo_obb_test_EO_full_s1" "EO_obb_full_s2:yolo_obb_test_EO_full_s2" "EO_obb_full_s3:yolo_obb_test_EO_full_s3"; do
  n=${pair%%:*}; pl=${pair##*:}
  python3 src/align_flips.py --size --plain $I/$pl.json --flips $S/obb_${n}_s896.json,$S/obb_${n}_s1152.json 2>&1 | grep -v Warning
done
for pair in "v1_full:mrcnn_eo_v1_quads_test_EO" "v2_full:mrcnn_eo_v2_quads_test_EO" "v1_s2_full:mrcnn_eo_v1_s2_quads_test_EO" "v2_s2_full:mrcnn_eo_v2_s2_quads_test_EO" "v1_s3_full:mrcnn_eo_v1_s3_quads_test_EO" "v2_s3_full:mrcnn_eo_v2_s3_quads_test_EO"; do
  n=${pair%%:*}; pl=${pair##*:}
  python3 src/align_flips.py --size --plain $I/$pl.json --flips $S/mrcnn_eo_${n}_s0.85.json,$S/mrcnn_eo_${n}_s1.05.json 2>&1 | grep -v Warning
done
