#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; KT=${KT:-6}; TAG=${TAG:-t}
keep() { python3 - "$1" "$2" <<'PY'
import json, sys
A = json.load(open(sys.argv[1])); B = json.load(open(sys.argv[2])); n = 0
for k in A:
    for i, qb in enumerate(B.get(k) or []):
        if qb is None and A[k][i] is not None: A[k][i] = None; n += 1
json.dump(A, open(sys.argv[1], "w")); print(f"coverage kept to the base recipe: {n} quad(s) left to the next entries")
PY
}
B2=$I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json; R=$O/rtdetr_style_indexed.json
D=$O/dfine_style_x3s_indexed.json; E16=$O/deimv2_style_x1600_indexed.json; D19=$O/dfine_style_x1920_indexed.json
RMS=${RMS:-$O/rtdetr_ms2_indexed.json}
PXB=$I/yolo_pseudo11xb_fsa_indexed_IR_new.json; P26B=$I/yolo_pseudo26xb_fsa_indexed_IR_new.json; HR=$I/yolo_pseudo11lhr3b_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y"; done; for i in $(seq 12); do G="$G r$i=indexed:$R"; done
for i in $(seq 18); do G="$G d$i=indexed:$D"; done; for i in $(seq 6); do G="$G n$i=indexed:$E16"; done; for i in $(seq 6); do G="$G m$i=indexed:$D19"; done
for i in $(seq $KT); do G="$G t$i=indexed:$RMS"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PXB"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
BH=$O/avg_base11nm_style48_y6r12d18e16x6d19x6_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json
OH=$O/avg_base11nm_style48_y6r12d18e16x6d19x6${TAG}${KT}_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $OH $P $G $Q $H | tail -1 | cut -c1-110
keep $OH $BH
echo "hotspot recipe + RT-DETR-L family x$KT vs the best's (x1.0174):"; python3 scripts/outlines/cmpq.py $OH $BH 1.0174
