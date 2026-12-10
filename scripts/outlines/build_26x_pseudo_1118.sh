#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; KS=${KS:-4}; M=${M:-26x}
python3 src/merge_pseudo.py --model $M --names a,b --tag x | cut -c1-140
X=$I/yolo_quads_test_raw_${M}_pseudo_x.json
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
L=""; for f in flip/raw_IR_${M}_pseudo_x_h flip/raw_IR_${M}_pseudo_x_v flip/raw_IR_${M}_pseudo_x_hv scale/raw_IR_${M}_pseudo_x_s1152 scale/raw_IR_${M}_pseudo_x_s1408; do
  L="$L${L:+,}$I/$f.json"
done
python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips $L 2>&1 | grep -v Warning | cut -c1-150
F=$I/yolo_pseudo${M}_fsa_indexed_IR_new.json
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $F ${X%.json}_al.json $(echo "$L" | tr ',' '\n' | sed 's/\.json$/_al.json/') | tail -1 | cut -c1-140
B=$I/avg_yfsa3_mfsa2_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json
R=$O/rtdetr_style_indexed.json; MR=$O/mrcnn_style_indexed.json; PX=$I/yolo_pseudo11x_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done; for i in 1 2 3 4; do G="$G m$i=indexed:$MR"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PX"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$F"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefam16x4_p4x4_${M}_r_rect_quads_test_IR_new.json $P $G $Q | tail -1 | cut -c1-110
S=$I/avg_yfsa2_mfsa1_ofsa1_p2_r_rect_quads_test_IR_new.json
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S"; done
G="y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y y4=indexed:$Y r1=indexed:$R r2=indexed:$R r3=indexed:$R m1=indexed:$MR m2=indexed:$MR m3=indexed:$MR"
Z=""; for i in $(seq $KS); do Z="$Z z$i=indexed:$F"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $I/avg_solar14_style10_${M}${KS}_rect_quads_test_IR_new.json $P $G $Z | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "$M family vs 11x family:"; python3 $C $F $PX
echo "$M family vs hotspot recipe:"; python3 $C $F $O/avg_base11_stylefam16x4_p0x8_r_rect_quads_test_IR_new.json
echo "hotspot recipe p4x4_$M vs 11-18 best (x1.0137):"; python3 $C $O/avg_base11_stylefam16x4_p4x4_${M}_r_rect_quads_test_IR_new.json $O/avg_base11_stylefam16x4_p0x8_r_rect_quads_test_IR_new.json 1.0137
echo "IR solar recipe + $M x$KS vs 11-18 best (x1.0141):"; python3 $C $I/avg_solar14_style10_${M}${KS}_rect_quads_test_IR_new.json $I/avg_solar14_style10_rect_quads_test_IR_new.json 1.0141
if [ "$M" != 26x ]; then
  echo "$M family vs 26x family:"; python3 $C $F $I/yolo_pseudo26x_fsa_indexed_IR_new.json
  echo "hotspot recipe p4x4_$M vs p4x4_26x (x1.0138):"; python3 $C $O/avg_base11_stylefam16x4_p4x4_${M}_r_rect_quads_test_IR_new.json $O/avg_base11_stylefam16x4_p4x4_26x_r_rect_quads_test_IR_new.json 1.0138
  echo "IR solar recipe + $M x$KS vs + 26x x4 (x1.0149):"; python3 $C $I/avg_solar14_style10_${M}${KS}_rect_quads_test_IR_new.json $I/avg_solar14_style10_26x4_rect_quads_test_IR_new.json 1.0149
fi
