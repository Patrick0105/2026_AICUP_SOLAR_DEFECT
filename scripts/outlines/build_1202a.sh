#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; T=${TRIM:-0.1}; SUF=$([ "$T" = "0" ] && echo "" || echo "_trim$T")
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
D19=$O/dfine_style_x1920_indexed.json; D22=$O/dfine_style_x2240_indexed.json
RM2=$O/rtdetr_ms2_indexed.json; RM5=$O/rtdetr_ms5_indexed.json
B2=$I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json
PXB=$I/yolo_pseudo11xb_fsa_indexed_IR_new.json; P26B=$I/yolo_pseudo26xb_fsa_indexed_IR_new.json; HR=$I/yolo_pseudo11lhr3b_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y"; done; for i in $(seq 12); do G="$G r$i=indexed:$R"; done
for i in $(seq 18); do G="$G d$i=indexed:$D"; done; for i in $(seq 6); do G="$G n$i=indexed:$E16"; done; for i in $(seq 6); do G="$G m$i=indexed:$D19"; done
for i in $(seq 6); do G="$G t$i=indexed:$RM5"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PXB"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
BH=$O/avg_base11nm_style48_y6r12d18e16x6d19x6_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json
OH=$O/avg_base11nm_style48_y6r12d18e16x6d19x6t56_p4x4b_26xb_11lhr3b4_r${SUF}_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --trim $T --out $OH $P $G $Q $H | tail -1 | cut -c1-110
keep $OH $BH
S2B=$I/avg_yfsa2B_ofsa1_p2_r_rect_quads_test_IR_new.json; STB=$I/yolo_style4x4B_fsa_indexed_IR_new.json
X3B=$I/yolo_pseudo11xr3b_fsa_indexed_IR_new.json; X3S1B=$I/yolo_pseudo11xr3s1b_fsa_indexed_IR_new.json
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2B"; done
G="y1=indexed:$STB y2=indexed:$STB y3=indexed:$STB y4=indexed:$STB"; for i in $(seq 6); do G="$G r$i=indexed:$R"; done
for i in $(seq 12); do G="$G d$i=indexed:$D"; done; for i in $(seq 6); do G="$G n$i=indexed:$E16"; done; for i in $(seq 12); do G="$G m$i=indexed:$D19"; done
for i in $(seq 6); do G="$G t$i=indexed:$RM2"; done; for i in $(seq 6); do G="$G q$i=indexed:$D22"; done
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26B"; done
W=""; for i in 1 2 3 4; do W="$W w$i=indexed:$X3B"; done; X=""; for i in 1 2 3 4; do X="$X v$i=indexed:$X3S1B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
BS=$I/avg_allB_solar_r6d12e16x6d19x12t6_11lhr3b4_rect_quads_test_IR_new.json
OS=$I/avg_allB_solar_r6d12e16x6d19x12t6d22x6${SUF}_11lhr3b4_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --trim $T --out $OS $P $G $Z $W $X $H | tail -1 | cut -c1-110
keep $OS $BS
if [ "$T" != "0" ]; then
  echo "hotspot trimmed ($T) vs the best's (x1.0175):"; python3 scripts/outlines/cmpq.py $OH ${OH/$SUF/} 1.0175
  echo "solar trimmed ($T) vs the best's (x1.0196):"; python3 scripts/outlines/cmpq.py $OS ${OS/$SUF/} 1.0196
fi
