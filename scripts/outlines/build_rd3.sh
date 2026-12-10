#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=outputs/ir; O=$I/style; R=${R:-}
Y=$I/yolo_ens9fsa${R}_indexed_IR_new.json; M=$I/mrcnn_ens4fsa${R}_indexed_IR_new.json
OB=$I/obb_ens4fsa_indexed_IR_new.json; RT=$I/rtdetr_ens1fa_indexed_IR_new.json
B=$I/avg_yfsa3_mfsa2_ofsa3_rd3${R}_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 4 --out $B y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y \
  m1=indexed:$M m2=indexed:$M o1=indexed:$OB o2=indexed:$OB o3=indexed:$OB r1=indexed:$RT r2=indexed:$RT r3=indexed:$RT 2>&1 | tail -1
[ -n "$R" ] || exit 0
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B"; done
X=$I/yolo_style4x2fsa_indexed_IR_new.json; G=""
for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$X r$i=indexed:$O/rtdetr_style_indexed.json"; done
for i in 1 2 3 4; do G="$G m$i=indexed:$O/mrcnn_style_indexed.json"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefam16x${R}_rect_quads_test_IR_new.json $P $G 2>&1 | tail -1
S=$I/yolo_stylefsa_indexed_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $I/avg_base11_style3${R}_rect_quads_test_IR_new.json $P \
  s1=indexed:$S s2=indexed:$S s3=indexed:$S 2>&1 | tail -1
