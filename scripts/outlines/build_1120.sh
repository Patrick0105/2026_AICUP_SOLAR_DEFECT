#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style
B=$I/avg_yfsa3_mfsa2_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json
R=$O/rtdetr_style_indexed.json; MR=$O/mrcnn_style_indexed.json; PX=$I/yolo_pseudo11x_fsa_indexed_IR_new.json
P26=$I/yolo_pseudo26x_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PX"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_style12_y6r6_p4x4_26x_r_rect_quads_test_IR_new.json $P $G $Q | tail -1 | cut -c1-110
S=$I/avg_yfsa2_mfsa1_ofsa1_p2_r_rect_quads_test_IR_new.json
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S"; done
G="y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y y4=indexed:$Y r1=indexed:$R r2=indexed:$R r3=indexed:$R m1=indexed:$MR m2=indexed:$MR m3=indexed:$MR"
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $I/avg_solar14_style10_26x8_rect_quads_test_IR_new.json $P $G $Z | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "hotspot recipe without Mask R-CNN style vs best (x1.0138):"; python3 $C $O/avg_base11_style12_y6r6_p4x4_26x_r_rect_quads_test_IR_new.json $O/avg_base11_stylefam16x4_p4x4_26x_r_rect_quads_test_IR_new.json 1.0138
echo "IR solar recipe + 26x x8 vs best (x1.0149):"; python3 $C $I/avg_solar14_style10_26x8_rect_quads_test_IR_new.json $I/avg_solar14_style10_26x4_rect_quads_test_IR_new.json 1.0149
Y9=$I/yolo_ens9fsa_r_indexed_IR_new.json; OB=$I/obb_ens4fsa_indexed_IR_new.json; RT=$I/rtdetr_ens1fa_indexed_IR_new.json
PS=$I/yolo_pseudo2_fsa_indexed_IR_new.json
B2=$I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 4 --out $B2 y1=indexed:$Y9 y2=indexed:$Y9 y3=indexed:$Y9 \
  o1=indexed:$OB o2=indexed:$OB o3=indexed:$OB r1=indexed:$RT r2=indexed:$RT r3=indexed:$RT | tail -1 | cut -c1-110
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PX"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11nm_style12_y6r6_p4x4_26x_r_rect_quads_test_IR_new.json $P $G $Q | tail -1 | cut -c1-110
S2=$I/avg_yfsa2_ofsa1_p2_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 3 --out $S2 y1=indexed:$Y9 y2=indexed:$Y9 o1=indexed:$OB \
  p1=indexed:$PS p2=indexed:$PS | tail -1 | cut -c1-110
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2"; done
G="y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y y4=indexed:$Y r1=indexed:$R r2=indexed:$R r3=indexed:$R"
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $I/avg_solar14nm_style7_26x8_rect_quads_test_IR_new.json $P $G $Z | tail -1 | cut -c1-110
echo "hotspot recipe, base without Mask R-CNN, vs 11-20 #02 (x1.0149):"; python3 $C $O/avg_base11nm_style12_y6r6_p4x4_26x_r_rect_quads_test_IR_new.json $O/avg_base11_style12_y6r6_p4x4_26x_r_rect_quads_test_IR_new.json 1.0149
echo "IR solar recipe without Mask R-CNN vs 11-20 #02 (x1.0155):"; python3 $C $I/avg_solar14nm_style7_26x8_rect_quads_test_IR_new.json $I/avg_solar14_style10_26x8_rect_quads_test_IR_new.json 1.0155
