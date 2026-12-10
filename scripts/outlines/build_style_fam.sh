#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=outputs/ir; O=$I/style
A="python3 src/align_flips.py --size"
M=""
for pair in "v2:mrcnn_v2_s2_quads_test_IR" "v1:mrcnn_v1_quads_test_IR"; do
  n=${pair%%:*}; p=${pair##*:}; L=""
  for f in "" _h _v _hv _s1.8 _s2.2; do
    [ -f $O/mrcnn_$n$f.json ] || continue
    L="$L,$O/mrcnn_$n$f.json"; M="$M $O/mrcnn_$n${f}_al.json"
  done
  $A --plain $I/$p.json --flips "${L#,}" 2>&1 | grep -v Warning
done
L=""; R=""
for f in "" _h _v _hv; do L="$L,$O/rtdetr$f.json"; R="$R $O/rtdetr${f}_al.json"; done
$A --plain $I/yolo_quads_test_raw_11l.json --flips "${L#,}" 2>&1 | grep -v Warning
python3 src/ens_indexed.py --mod IR --sites new --min 6 --out $O/mrcnn_style_indexed.json $M | tail -1
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $O/rtdetr_style_indexed.json $R | tail -1
B=$I/avg_yfsa3_mfsa2_ofsa3_rd3_rect_quads_test_IR_new.json; Y=$I/yolo_style4fsa_indexed_IR_new.json
P=""
for i in 1 2 3 4 5 6 7 8 9 10 11; do P="$P b$i=indexed:$B"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefam8_rect_quads_test_IR_new.json $P \
  y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y m1=indexed:$O/mrcnn_style_indexed.json m2=indexed:$O/mrcnn_style_indexed.json \
  r1=indexed:$O/rtdetr_style_indexed.json r2=indexed:$O/rtdetr_style_indexed.json r3=indexed:$O/rtdetr_style_indexed.json 2>&1 | tail -1
Q=""; V=""
for z in 0 1; do
  L=""
  for f in "" _h _v _hv _s1152 _s1408; do L="$L,$O/obb_s$z$f.json"; V="$V $O/obb_s$z${f}_al.json"; done
  [ -f $O/obb_s$z.json ] && $A --plain $I/yolo_obb_test_IR.json --flips "${L#,}" 2>&1 | grep -v Warning
done
[ -z "$V" ] || python3 src/ens_indexed.py --mod IR --sites new --min 6 --out $O/obb_style_indexed.json $V | tail -1
F=""
for i in 1 2 3 4 5 6; do F="$F y$i=indexed:$Y r$i=indexed:$O/rtdetr_style_indexed.json"; done
for i in 1 2 3 4; do F="$F m$i=indexed:$O/mrcnn_style_indexed.json"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefam16_rect_quads_test_IR_new.json $P $F 2>&1 | tail -1
G=""
for i in 1 2 3 4 5 6; do G="$G o$i=indexed:$O/obb_style_indexed.json"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefam22_rect_quads_test_IR_new.json $P $F $G 2>&1 | tail -1
