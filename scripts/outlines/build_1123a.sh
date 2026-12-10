#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; M=11lr3; K=${K:-4}
python3 src/merge_pseudo.py --model $M --names a,b --tag x | cut -c1-140
X=$I/yolo_quads_test_raw_${M}_pseudo_x.json
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
L=""; for f in flip/raw_IR_${M}_pseudo_x_h flip/raw_IR_${M}_pseudo_x_v flip/raw_IR_${M}_pseudo_x_hv scale/raw_IR_${M}_pseudo_x_s1152 scale/raw_IR_${M}_pseudo_x_s1408; do
  L="$L${L:+,}$I/$f.json"
done
python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips $L 2>&1 | grep -v Warning | cut -c1-150
F=$I/yolo_pseudo${M}_fsa_indexed_IR_new.json
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $F ${X%.json}_al.json $(echo "$L" | tr ',' '\n' | sed 's/\.json$/_al.json/') | tail -1 | cut -c1-140
Y=$I/yolo_style4x4fsa_indexed_IR_new.json; R=$O/rtdetr_style_indexed.json; S2=$I/avg_yfsa2_ofsa1_p2_r_rect_quads_test_IR_new.json
P26=$I/yolo_pseudo26x_fsa_indexed_IR_new.json; PX3=$I/yolo_pseudo11xr3_fsa_indexed_IR_new.json
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2"; done
G="y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y y4=indexed:$Y r1=indexed:$R r2=indexed:$R r3=indexed:$R"
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26"; done
W=""; for i in 1 2 3 4; do W="$W w$i=indexed:$PX3"; done
V=""; for i in $(seq $K); do V="$V v$i=indexed:$F"; done
OUT=$I/avg_solar14nm_style7_26x8_11xr34_11lr3${K}_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $OUT $P $G $Z $W $V | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "11lr3 family vs round-1 11l family (pseudo11l):"; python3 $C $F $I/yolo_pseudo11l_fsa_indexed_IR_new.json
echo "11lr3 family vs pseudo2 (in the base):"; python3 $C $F $I/yolo_pseudo2_fsa_indexed_IR_new.json
echo "11lr3 family vs round-3 11x family:"; python3 $C $F $PX3
echo "11lr3 family vs round-1 26x family:"; python3 $C $F $P26
echo "IR solar recipe + 11lr3 x$K vs best (x1.0173):"; python3 $C $OUT $I/avg_solar14nm_style7_26x8_11xr34_rect_quads_test_IR_new.json 1.0173
