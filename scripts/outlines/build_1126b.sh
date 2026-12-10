#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; K=${K:-4}
EX=${EX:-$I/yolo_pseudo11xdhr3_fsa_indexed_IR_new.json}; ET=$(basename $EX | sed 's/^yolo_pseudo//; s/_fsa_indexed_IR_new.json$//')
B2B=$I/avg_yfsa3B_ofsa3_rd3_r_rect_quads_test_IR_new.json; S2B=$I/avg_yfsa2B_ofsa1_p2_r_rect_quads_test_IR_new.json
STB=$I/yolo_style4x4B_fsa_indexed_IR_new.json; R=$O/rtdetr_style_indexed.json
PXB=$I/yolo_pseudo11xb_fsa_indexed_IR_new.json; P26B=$I/yolo_pseudo26xb_fsa_indexed_IR_new.json
X3B=$I/yolo_pseudo11xr3b_fsa_indexed_IR_new.json; X3S1B=$I/yolo_pseudo11xr3s1b_fsa_indexed_IR_new.json
HR=$I/yolo_pseudo11lhr3b_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2B"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$STB r$i=indexed:$R"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PXB"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
E=""; for i in $(seq $K); do E="$E e$i=indexed:$EX"; done
OH=$O/avg_allB_hot_11lhr3b4_${ET}${K}_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $OH $P $G $Q $H $E | tail -1 | cut -c1-110
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2B"; done
G="y1=indexed:$STB y2=indexed:$STB y3=indexed:$STB y4=indexed:$STB r1=indexed:$R r2=indexed:$R r3=indexed:$R"
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26B"; done
W=""; for i in 1 2 3 4; do W="$W w$i=indexed:$X3B"; done; V=""; for i in 1 2 3 4; do V="$V v$i=indexed:$X3S1B"; done
OS=$I/avg_allB_solar_11lhr3b4_${ET}${K}_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $OS $P $G $Z $W $V $H $E | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "hotspot recipe + $ET x$K vs 11-26 #02's (x1.0165):"; python3 $C $OH $O/avg_allB_hot_11lhr3b4_rect_quads_test_IR_new.json 1.0165
echo "solar recipe + $ET x$K vs 11-26 #02's (x1.0186):"; python3 $C $OS $I/avg_allB_solar_11lhr3b4_rect_quads_test_IR_new.json 1.0186
