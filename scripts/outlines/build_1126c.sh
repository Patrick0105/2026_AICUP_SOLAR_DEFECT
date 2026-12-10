#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style
B2=$I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json; R=$O/rtdetr_style_indexed.json
PXB=$I/yolo_pseudo11xb_fsa_indexed_IR_new.json; P26B=$I/yolo_pseudo26xb_fsa_indexed_IR_new.json
HR=$I/yolo_pseudo11lhr3b_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PXB"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
OH=$O/avg_base11nm_style12_y6r6_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $OH $P $G $Q $H | tail -1 | cut -c1-110
echo "hotspot recipe (both halves) vs the best's (x1.0157):"
python3 scripts/outlines/cmpq.py $OH $O/avg_base11nm_style12_y6r6_p4x4b_26xb_11lhr3b4h_r_rect_quads_test_IR_new.json 1.0157
