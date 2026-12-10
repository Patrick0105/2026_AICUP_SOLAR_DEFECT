#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; KQ=${KQ:-6}; KE=${KE:-0}; KF=${KF:-0}; KG=${KG:-0}; KH=${KH:-0}
keep() { python3 - "$1" "$2" <<'PY'
import json, sys
A = json.load(open(sys.argv[1])); B = json.load(open(sys.argv[2])); n = 0
for k in A:
    for i, qb in enumerate(B.get(k) or []):
        if qb is None and A[k][i] is not None: A[k][i] = None; n += 1
json.dump(A, open(sys.argv[1], "w")); print(f"coverage kept to the base recipe: {n} quad(s) left to the next entries")
PY
}
R=$O/rtdetr_style_indexed.json; D=$O/dfine_style_x3s_indexed.json; E16=$O/deimv2_style_x1600_indexed.json
D19=$O/dfine_style_x1920_indexed.json; D22=$O/dfine_style_x2240_indexed.json; RM5=$O/rtdetr_ms5_indexed.json
E19F=${E19F:-deimv2_style_x1920}; E19=$O/${E19F}_indexed.json; ET=e19${E19F#deimv2_style_x1920}; ET=${ET//_/}; D25=$O/dfine_style_x2560_indexed.json; D28=$O/dfine_style_x2880_indexed.json; D32=$O/dfine_style_x3200_indexed.json
B2=$I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json
PXB=$I/yolo_pseudo11xb_fsa_indexed_IR_new.json; P26B=$I/yolo_pseudo26xb_fsa_indexed_IR_new.json; HR=$I/yolo_pseudo11lhr3b_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y"; done; for i in $(seq 12); do G="$G r$i=indexed:$R"; done
for i in $(seq 18); do G="$G d$i=indexed:$D"; done; for i in $(seq 6); do G="$G n$i=indexed:$E16"; done; for i in $(seq 6); do G="$G m$i=indexed:$D19"; done
for i in $(seq 6); do G="$G t$i=indexed:$RM5"; done; for i in $(seq $KQ); do G="$G q$i=indexed:$D22"; done
for i in $(seq $KE); do G="$G e$i=indexed:$E19"; done; for i in $(seq $KF); do G="$G f$i=indexed:$D25"; done
for i in $(seq $KG); do G="$G g$i=indexed:$D28"; done; for i in $(seq $KH); do G="$G k$i=indexed:$D32"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PXB"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
BH=$O/avg_base11nm_style48_y6r12d18e16x6d19x6t56q6_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json
TAG=q${KQ}; [ "$KE" -gt 0 ] && TAG="${TAG}${ET}x${KE}"; [ "$KF" -gt 0 ] && TAG="${TAG}f25x${KF}"; [ "$KG" -gt 0 ] && TAG="${TAG}f28x${KG}"; [ "$KH" -gt 0 ] && TAG="${TAG}f32x${KH}"
[ "$TAG" = q6 ] && { echo "q6 alone is the best's recipe (build_1203a.sh KQ=6); nothing to build"; exit 1; }
OH=$O/avg_base11nm_style48_y6r12d18e16x6d19x6t56${TAG}_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $OH $P $G $Q $H | tail -1 | cut -c1-110
keep $OH $BH
echo "hotspot recipe $TAG vs the best's (q6, x1.0176):"; python3 scripts/outlines/cmpq.py $OH $BH 1.0176
