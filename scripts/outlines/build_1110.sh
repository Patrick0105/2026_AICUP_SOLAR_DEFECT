#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style
B=$I/avg_yfsa3_mfsa2_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json
R=$O/rtdetr_style_indexed.json; M=$O/mrcnn_style_indexed.json
PX=$I/yolo_pseudo11x_fsa_indexed_IR_new.json; R2=$I/yolo_pseudo11x_r2_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done; for i in 1 2 3 4; do G="$G m$i=indexed:$M"; done
Q=""; for i in $(seq 8); do Q="$Q p$i=indexed:$PX"; done
Z=""; for i in $(seq 8); do Z="$Z q$i=indexed:$R2"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefam16x4_p0x8_r2x8_r_rect_quads_test_IR_new.json $P $G $Q $Z
S=$I/avg_yfsa2_mfsa1_ofsa1_p2_r_rect_quads_test_IR_new.json
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S"; done
G="y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y y4=indexed:$Y r1=indexed:$R r2=indexed:$R r3=indexed:$R m1=indexed:$M m2=indexed:$M m3=indexed:$M"
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $I/avg_solar14_style10_rect_quads_test_IR_new.json $P $G
