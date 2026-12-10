#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=outputs/ir; O=$I/style
A="python3 src/align_flips.py --size"
M=""
for pair in "v2:mrcnn_v2_s2_quads_test_IR" "v1:mrcnn_v1_quads_test_IR" "v2b:mrcnn_v2_s2_quads_test_IR" "v1b:mrcnn_v1_quads_test_IR"; do
  n=${pair%%:*}; p=${pair##*:}; L=""
  for f in "" _h _v _hv _s1.8 _s2.2; do
    [ -f $O/mrcnn_$n$f.json ] || continue
    L="$L,$O/mrcnn_$n$f.json"; M="$M $O/mrcnn_$n${f}_al.json"
  done
  $A --plain $I/$p.json --flips "${L#,}" 2>&1 | grep -v Warning | tail -1
done
L=""; R=""
for t in "" 1; do for f in "" _h _v _hv; do L="$L,$O/rtdetr$t$f.json"; R="$R $O/rtdetr$t${f}_al.json"; done; done
$A --plain $I/yolo_quads_test_raw_11l.json --flips "${L#,}" 2>&1 | grep -v Warning | tail -1
python3 src/ens_indexed.py --mod IR --sites new --min 11 --out $O/mrcnn_style2_indexed.json $M | tail -1
python3 src/ens_indexed.py --mod IR --sites new --min 4 --out $O/rtdetr_style2_indexed.json $R | tail -1
B=$I/avg_yfsa3_mfsa2_ofsa3_rd3_rect_quads_test_IR_new.json; Y=$I/yolo_style4fsa_indexed_IR_new.json
P=""
for i in 1 2 3 4 5 6 7 8 9 10 11; do P="$P b$i=indexed:$B"; done
F=""
for i in 1 2 3 4 5 6; do F="$F y$i=indexed:$Y r$i=indexed:$O/rtdetr_style2_indexed.json"; done
for i in 1 2 3 4; do F="$F m$i=indexed:$O/mrcnn_style2_indexed.json"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefam2_16_rect_quads_test_IR_new.json $P $F 2>&1 | tail -1
if [ -f $O/rtdetrx0.json ]; then
  L=""; X=""
  for f in "" _h _v _hv; do L="$L,$O/rtdetrx0$f.json"; X="$X $O/rtdetrx0${f}_al.json"; done
  $A --plain $I/yolo_quads_test_raw_11l.json --flips "${L#,}" 2>&1 | grep -v Warning | tail -1
  python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $O/rtdetrx_style_indexed.json $X | tail -1
  F=""
  for i in 1 2 3 4 5 6; do F="$F y$i=indexed:$Y r$i=indexed:$O/rtdetrx_style_indexed.json"; done
  for i in 1 2 3 4; do F="$F m$i=indexed:$O/mrcnn_style2_indexed.json"; done
  python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefamx_16_rect_quads_test_IR_new.json $P $F 2>&1 | tail -1
fi
