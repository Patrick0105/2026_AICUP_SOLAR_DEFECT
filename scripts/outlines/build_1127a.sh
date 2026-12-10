#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style
B2=$I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json; R=$O/rtdetr_style_indexed.json
PXB=$I/yolo_pseudo11xb_fsa_indexed_IR_new.json; P26B=$I/yolo_pseudo26xb_fsa_indexed_IR_new.json
HR=$I/yolo_pseudo11lhr3b_fsa_indexed_IR_new.json; D3=$I/yolo_pseudo26xd3_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PXB"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
D=""; for i in 1 2 3 4; do D="$D d$i=indexed:$D3"; done
OH=$O/avg_base11nm_style12_y6r6_p4x4b_26xb_11lhr3b4_26xd34_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $OH $P $G $Q $D $H | tail -1 | cut -c1-110
echo "hotspot recipe + 26xd3 x4 vs the best's (x1.0159):"
python3 scripts/outlines/cmpq.py $OH $O/avg_base11nm_style12_y6r6_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json 1.0159
S2B=$I/avg_yfsa2B_ofsa1_p2_r_rect_quads_test_IR_new.json; STB=$I/yolo_style4x4B_fsa_indexed_IR_new.json
X3B=$I/yolo_pseudo11xr3b_fsa_indexed_IR_new.json; X3S1B=$I/yolo_pseudo11xr3s1b_fsa_indexed_IR_new.json
HRH=$I/yolo_pseudo11lhr3bh_fsa_indexed_IR_new.json; D4=$I/yolo_pseudo11xd4_fsa_indexed_IR_new.json
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2B"; done
G="y1=indexed:$STB y2=indexed:$STB y3=indexed:$STB y4=indexed:$STB r1=indexed:$R r2=indexed:$R r3=indexed:$R"
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26B"; done
W=""; for i in 1 2 3 4; do W="$W w$i=indexed:$X3B"; done; V=""; for i in 1 2 3 4; do V="$V v$i=indexed:$X3S1B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HRH"; done
E=""; for i in 1 2 3 4; do E="$E e$i=indexed:$D4"; done
OS=$I/avg_allB_solar_11lhr3bh4_11xd44_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $OS $P $G $Z $W $V $H $E | tail -1 | cut -c1-110
echo "solar recipe + 11xd4 x4 vs the best's (x1.0185):"
python3 scripts/outlines/cmpq.py $OS $I/avg_allB_solar_11lhr3bh4_rect_quads_test_IR_new.json 1.0185
