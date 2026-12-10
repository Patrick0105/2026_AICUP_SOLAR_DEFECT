#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style
B2=$I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json; R=$O/rtdetr_style_indexed.json
PX=$I/yolo_pseudo11x_fsa_indexed_IR_new.json; P26=$I/yolo_pseudo26x_fsa_indexed_IR_new.json; P3=$I/yolo_pseudo11xr3_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PX"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26"; done; for i in 9 10 11 12; do Q="$Q p$i=indexed:$P3"; done
OUT=$O/avg_base11nm_style12_y6r6_p4x4_26x_11xr3x4_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $OUT $P $G $Q | tail -1 | cut -c1-110
echo "hotspot recipe + 11xr3 x4 vs best (x1.0153):"; python3 scripts/outlines/cmpq.py $OUT $O/avg_base11nm_style12_y6r6_p4x4_26x_r_rect_quads_test_IR_new.json 1.0153
