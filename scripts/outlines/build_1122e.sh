#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; K=${K:-4}; KH=${KH:-$K}
F=$I/sam2_rect_indexed_IR_new.json
Y=$I/yolo_style4x4fsa_indexed_IR_new.json; R=$O/rtdetr_style_indexed.json; S2=$I/avg_yfsa2_ofsa1_p2_r_rect_quads_test_IR_new.json
P26=$I/yolo_pseudo26x_fsa_indexed_IR_new.json; P3=$I/yolo_pseudo11xr3_fsa_indexed_IR_new.json; PX=$I/yolo_pseudo11x_fsa_indexed_IR_new.json
B2=$I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json
SM=""; for i in $(seq $K); do SM="$SM m$i=indexed:$F"; done
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2"; done
G="y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y y4=indexed:$Y r1=indexed:$R r2=indexed:$R r3=indexed:$R"
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26"; done; W=""; for i in 1 2 3 4; do W="$W w$i=indexed:$P3"; done
OUT=$I/avg_solar14nm_style7_26x8_11xr34_sam2${K}_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $OUT $P $G $Z $W $SM | tail -1 | cut -c1-110
SH=""; for i in $(seq $KH); do SH="$SH m$i=indexed:$F"; done
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PX"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26"; done
OUTH=$O/avg_base11nm_style12_y6r6_p4x4_26x_sam2${KH}_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $OUTH $P $G $Q $SH | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "SAM 2 family vs the IR solar recipe (its prompts):"; python3 $C $F $I/avg_solar14nm_style7_26x8_rect_quads_test_IR_new.json
echo "IR solar recipe + SAM 2 x$K vs best (x1.0173):"; python3 $C $OUT $I/avg_solar14nm_style7_26x8_11xr34_rect_quads_test_IR_new.json 1.0173
echo "hotspot recipe + SAM 2 x$KH vs best (x1.0153):"; python3 $C $OUTH $O/avg_base11nm_style12_y6r6_p4x4_26x_r_rect_quads_test_IR_new.json 1.0153
