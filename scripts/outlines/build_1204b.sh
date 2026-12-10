#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style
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
D19=$O/dfine_style_x1920_indexed.json; RMS=$O/rtdetr_ms2_indexed.json; D22=$O/dfine_style_x2240_indexed.json; D25=$O/dfine_style_x2560_indexed.json; KF=${KF:-6}; E19F=${E19F:-deimv2_style_x1920}; E19=$O/${E19F}_indexed.json; ET=e19${E19F#deimv2_style_x1920}; ET=${ET//_/}; KE=${KE:-0}; D28=$O/dfine_style_x2880_indexed.json; KG=${KG:-0}; D32=$O/dfine_style_x3200_indexed.json; KH=${KH:-0}
P26B=$I/yolo_pseudo26xb_fsa_indexed_IR_new.json; HR=$I/yolo_pseudo11lhr3b_fsa_indexed_IR_new.json
S2B=$I/avg_yfsa2B_ofsa1_p2_r_rect_quads_test_IR_new.json; STB=$I/yolo_style4x4B_fsa_indexed_IR_new.json
X3B=$I/yolo_pseudo11xr3b_fsa_indexed_IR_new.json; X3S1B=$I/yolo_pseudo11xr3s1b_fsa_indexed_IR_new.json
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2B"; done
G="y1=indexed:$STB y2=indexed:$STB y3=indexed:$STB y4=indexed:$STB"; for i in $(seq 6); do G="$G r$i=indexed:$R"; done
for i in $(seq 12); do G="$G d$i=indexed:$D"; done; for i in $(seq 6); do G="$G n$i=indexed:$E16"; done; for i in $(seq 12); do G="$G m$i=indexed:$D19"; done
for i in $(seq 6); do G="$G t$i=indexed:$RMS"; done; for i in $(seq 12); do G="$G q$i=indexed:$D22"; done; for i in $(seq $KE); do G="$G e$i=indexed:$E19"; done; for i in $(seq $KF); do G="$G f$i=indexed:$D25"; done; for i in $(seq $KG); do G="$G g$i=indexed:$D28"; done; for i in $(seq $KH); do G="$G k$i=indexed:$D32"; done
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26B"; done
W=""; for i in 1 2 3 4; do W="$W w$i=indexed:$X3B"; done; X=""; for i in 1 2 3 4; do X="$X v$i=indexed:$X3S1B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
BS=$I/avg_allB_solar_r6d12e16x6d19x12t6d22x12_11lhr3b4_rect_quads_test_IR_new.json
T=""; [ "$KE" -gt 0 ] && T="${ET}x${KE}"; [ "$KF" -gt 0 ] && T="${T}f25x${KF}"; [ "$KG" -gt 0 ] && T="${T}f28x${KG}"; [ "$KH" -gt 0 ] && T="${T}f32x${KH}"
[ -n "$T" ] || { echo "no added member: that is the best's solar recipe (build_1201c.sh KD=12); nothing to build"; exit 1; }
OS=$I/avg_allB_solar_r6d12e16x6d19x12t6d22x12${T}_11lhr3b4_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $OS $P $G $Z $W $X $H | tail -1 | cut -c1-110
keep $OS $BS
echo "solar recipe + $T vs the best's (x1.0196):"; python3 scripts/outlines/cmpq.py $OS $BS 1.0196
