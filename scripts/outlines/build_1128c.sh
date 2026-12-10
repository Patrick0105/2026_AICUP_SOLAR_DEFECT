#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style
B2=$I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json; R=$O/rtdetr_style_indexed.json
D=$O/dfine_style_x3s_indexed.json
PXB=$I/yolo_pseudo11xb_fsa_indexed_IR_new.json; P26B=$I/yolo_pseudo26xb_fsa_indexed_IR_new.json
HR=$I/yolo_pseudo11lhr3b_fsa_indexed_IR_new.json
if [ -z "${SKIP_HOT:-}" ]; then
  P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2"; done
  G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y"; done; for i in $(seq 12); do G="$G r$i=indexed:$R"; done
  for i in $(seq 12); do G="$G d$i=indexed:$D"; done
  Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PXB"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26B"; done
  H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
  OH=$O/avg_base11nm_style30_y6r12d12_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json
  python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $OH $P $G $Q $H | tail -1 | cut -c1-110
  python3 - "$OH" "$O/avg_base11nm_style24_y6r12d6_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json" <<'PY'
import json, sys
A = json.load(open(sys.argv[1])); B = json.load(open(sys.argv[2])); n = 0
for k in A:
    for i, qb in enumerate(B.get(k) or []):
        if qb is None and A[k][i] is not None: A[k][i] = None; n += 1
json.dump(A, open(sys.argv[1], "w")); print(f"coverage kept to the base recipe: {n} quad(s) left to the next entries")
PY
  echo "hotspot recipe with D-FINE-X x12 vs the best's (x1.0166):"
  python3 scripts/outlines/cmpq.py $OH $O/avg_base11nm_style24_y6r12d6_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json 1.0166
fi
[ -n "${NEW:-}" ] || exit 0
S2B=$I/avg_yfsa2B_ofsa1_p2_r_rect_quads_test_IR_new.json; STB=$I/yolo_style4x4B_fsa_indexed_IR_new.json
X3B=$I/yolo_pseudo11xr3b_fsa_indexed_IR_new.json; X3S1B=$I/yolo_pseudo11xr3s1b_fsa_indexed_IR_new.json
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2B"; done
G="y1=indexed:$STB y2=indexed:$STB y3=indexed:$STB y4=indexed:$STB"; for i in $(seq 6); do G="$G r$i=indexed:$R"; done
for i in $(seq 12); do G="$G d$i=indexed:$D"; done; for i in $(seq 6); do G="$G n$i=indexed:$NEW"; done
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26B"; done
W=""; for i in 1 2 3 4; do W="$W w$i=indexed:$X3B"; done; X=""; for i in 1 2 3 4; do X="$X v$i=indexed:$X3S1B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
OS=$I/avg_allB_solar_r6d12${TAG}6_11lhr3b4_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $OS $P $G $Z $W $X $H | tail -1 | cut -c1-110
echo "solar recipe with $TAG x6 vs the known best's (11-28 #02, x1.0191):"
python3 scripts/outlines/cmpq.py $OS $I/avg_allB_solar_r6d12_11lhr3b4_rect_quads_test_IR_new.json 1.0191
