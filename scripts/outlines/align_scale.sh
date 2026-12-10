#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=outputs/ir; S=$I/scale
for pair in "IR_11l_full:11l" "IR_11l_full_s1:11l_s1" "IR_11l_full_s2:11l_s2" "IR_11l_full_s3:11l_s3" "IR_11l_full_s4:11l_s4" "IR_11l_full_s5:11l_s5" "IR_11l_full_s6:11l_s6" "IR_11m_full_s1:11m_s1"; do
  n=${pair%%:*}; r=${pair##*:}
  python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_$r.json --flips $S/raw_${n}_s1152.json,$S/raw_${n}_s1408.json 2>&1 | grep -v Warning
done
for pair in "IR_obb_full:yolo_obb_test_IR" "IR_obb_full_s1:yolo_obb_test_IR_s1" "IR_obb_full_s2:yolo_obb_test_IR_s2" "IR_obb_full_s3:yolo_obb_test_IR_s3"; do
  n=${pair%%:*}; pl=${pair##*:}
  python3 src/align_flips.py --size --plain $I/$pl.json --flips $S/obb_${n}_s1152.json,$S/obb_${n}_s1408.json 2>&1 | grep -v Warning
done
for pair in "v1_full:mrcnn_v1_quads_test_IR" "v1_s2_full:mrcnn_v1_s2_quads_test_IR" "v2_s2_full:mrcnn_v2_s2_quads_test_IR"; do
  n=${pair%%:*}; pl=${pair##*:}
  python3 src/align_flips.py --size --plain $I/$pl.json --flips $S/mrcnn_${n}_s1.8.json,$S/mrcnn_${n}_s2.2.json 2>&1 | grep -v Warning
done
