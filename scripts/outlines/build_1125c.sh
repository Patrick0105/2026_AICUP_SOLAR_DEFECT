#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style
fam() {
  local M=$1
  python3 src/merge_pseudo.py --model $M --names a,b --tag x | cut -c1-140
  local X=$I/yolo_quads_test_raw_${M}_pseudo_x.json
  python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
  local L=""; for f in flip/raw_IR_${M}_pseudo_x_h flip/raw_IR_${M}_pseudo_x_v flip/raw_IR_${M}_pseudo_x_hv scale/raw_IR_${M}_pseudo_x_s1152 scale/raw_IR_${M}_pseudo_x_s1408; do
    L="$L${L:+,}$I/$f.json"
  done
  python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips $L 2>&1 | grep -v Warning | cut -c1-150
  python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $I/yolo_pseudo${M}_fsa_indexed_IR_new.json ${X%.json}_al.json \
    $(echo "$L" | tr ',' '\n' | sed 's/\.json$/_al.json/') | tail -1 | cut -c1-140
}
fam 11xb; fam 26xb
B2=$I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json; R=$O/rtdetr_style_indexed.json
PXB=$I/yolo_pseudo11xb_fsa_indexed_IR_new.json; P26B=$I/yolo_pseudo26xb_fsa_indexed_IR_new.json; HRH=$I/yolo_pseudo11lhr3bh_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PXB"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HRH"; done
OH=$O/avg_base11nm_style12_y6r6_p4x4b_26xb_11lhr3b4h_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $OH $P $G $Q $H | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "11x boxes vs 11x masks:"; python3 $C $PXB $I/yolo_pseudo11x_fsa_indexed_IR_new.json
echo "26x boxes vs 26x masks:"; python3 $C $P26B $I/yolo_pseudo26x_fsa_indexed_IR_new.json
echo "hotspot recipe (round-1 families from boxes) vs 11-25 #02's (x1.0155):"; python3 $C $OH $O/avg_base11nm_style12_y6r6_p4x4_26x_11lhr3b4h_r_rect_quads_test_IR_new.json 1.0155
S2=$I/avg_yfsa2_ofsa1_p2_r_rect_quads_test_IR_new.json; F0=$I/yolo_pseudo11xr3_fsa_indexed_IR_new.json; F1=$I/yolo_pseudo11xr3s1_fsa_indexed_IR_new.json
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2"; done
G="y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y y4=indexed:$Y r1=indexed:$R r2=indexed:$R r3=indexed:$R"
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26B"; done
W=""; for i in 1 2 3 4; do W="$W w$i=indexed:$F0"; done; V=""; for i in 1 2 3 4; do V="$V v$i=indexed:$F1"; done
S=""; for i in 1 2 3 4; do S="$S h$i=indexed:$HRH"; done
OS=$I/avg_solar14nm_style7_26xb8_11xr34_11xr3s14_11lhr3b4h_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $OS $P $G $Z $W $V $S | tail -1 | cut -c1-110
echo "IR solar recipe (26x from boxes) vs 11-25 #02's (x1.0173):"; python3 $C $OS $I/avg_solar14nm_style7_26x8_11xr34_11xr3s14_11lhr3b4h_rect_quads_test_IR_new.json 1.0173
