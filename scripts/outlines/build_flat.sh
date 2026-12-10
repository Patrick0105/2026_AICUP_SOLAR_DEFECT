#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=outputs/ir; F=${1:-$I/flat}
A="python3 src/align_flips.py --size"
E="python3 src/ens_indexed.py --mod IR --sites new"
Y=""
for pair in "IR_11l_full:11l" "IR_11l_full_s1:11l_s1" "IR_11l_full_s2:11l_s2" "IR_11l_full_s3:11l_s3" "IR_11l_full_s4:11l_s4" "IR_11l_full_s5:11l_s5" "IR_11l_full_s6:11l_s6" "IR_11m_full_s1:11m_s1"; do
  n=${pair%%:*}; r=${pair##*:}
  $A --plain $I/yolo_quads_test_raw_$r.json --flips $F/raw_$n.json 2>&1 | grep -v Warning
  Y="$Y $F/raw_${n}_al.json"
done
O=""
for pair in "IR_obb_full:yolo_obb_test_IR" "IR_obb_full_s1:yolo_obb_test_IR_s1" "IR_obb_full_s2:yolo_obb_test_IR_s2" "IR_obb_full_s3:yolo_obb_test_IR_s3"; do
  n=${pair%%:*}; p=${pair##*:}
  $A --plain $I/$p.json --flips $F/obb_$n.json 2>&1 | grep -v Warning
  O="$O $F/obb_${n}_al.json"
done
M=""
for pair in "v1_full:mrcnn_v1_quads_test_IR" "v1_s2_full:mrcnn_v1_s2_quads_test_IR" "v2_s2_full:mrcnn_v2_s2_quads_test_IR" "v2_r1_full:mrcnn_v2_r1_quads_test_IR"; do
  n=${pair%%:*}; p=${pair##*:}
  $A --plain $I/$p.json --flips $F/mrcnn_$n.json 2>&1 | grep -v Warning
  M="$M $F/mrcnn_${n}_al.json"
done
$A --plain $I/yolo_quads_test_raw_11l.json --flips $F/rtdetr.json 2>&1 | grep -v Warning
$E --min 4 --out $F/yolo_flat_indexed.json $Y | tail -1
$E --min 2 --out $F/obb_flat_indexed.json $O | tail -1
$E --min 2 --out $F/mrcnn_flat_indexed.json $M | tail -1
$E --min 1 --out $F/rtdetr_flat_indexed.json $F/rtdetr_al.json | tail -1
B="python3 src/build_avg_test.py --mod IR --sites new"
$B --min-parts 4 --out $F/avg_flat_rect_quads_test_IR_new.json y1=indexed:$F/yolo_flat_indexed.json y2=indexed:$F/yolo_flat_indexed.json \
  y3=indexed:$F/yolo_flat_indexed.json m1=indexed:$F/mrcnn_flat_indexed.json m2=indexed:$F/mrcnn_flat_indexed.json \
  o1=indexed:$F/obb_flat_indexed.json o2=indexed:$F/obb_flat_indexed.json o3=indexed:$F/obb_flat_indexed.json \
  r1=indexed:$F/rtdetr_flat_indexed.json r2=indexed:$F/rtdetr_flat_indexed.json r3=indexed:$F/rtdetr_flat_indexed.json 2>&1 | tail -1
$B --min-parts 2 --out $F/avg_plain_flat_rect_quads_test_IR_new.json \
  base=indexed:$I/avg_yfsa3_mfsa2_ofsa3_rd3_rect_quads_test_IR_new.json flat=indexed:$F/avg_flat_rect_quads_test_IR_new.json 2>&1 | tail -1
