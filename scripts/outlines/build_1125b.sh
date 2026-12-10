#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; M=${M:-11lhr3b}; KH=${KH:-4}; KS=${KS:-4}; T=${HALF:+h}
if [ -n "${HALF:-}" ]; then
  M=$M python3 - <<'PY'
import json, os
M = os.environ['M']
half = {s: h for h in "ab" for s in open(os.path.expanduser(f"pseudo_r3/{h}.txt")).read().split()}
P = tuple(p.replace("MM", M) for p in ("outputs/ir/yolo_quads_test_raw_MM_pseudo_{h}.json", "outputs/ir/flip/raw_IR_MM_pseudo_{h}_h.json",
     "outputs/ir/flip/raw_IR_MM_pseudo_{h}_v.json", "outputs/ir/flip/raw_IR_MM_pseudo_{h}_hv.json",
     "outputs/ir/scale/raw_IR_MM_pseudo_{h}_s1728.json", "outputs/ir/scale/raw_IR_MM_pseudo_{h}_s2112.json"))
for p in P:
    A = json.load(open(p.format(h="a")))
    out = {k: (v if half.get(os.path.basename(k).rsplit(".", 1)[0]) != "a" else []) for k, v in A.items()}
    json.dump(out, open(p.format(h="xh"), "w"))
    print(os.path.basename(p.format(h="xh")), "half b from model a,", sum(1 for k in A if half.get(os.path.basename(k).rsplit(".", 1)[0]) == "b"), "frames")
PY
else
  python3 src/merge_pseudo.py --model $M --names a,b --tag x --scales 1728,2112 | cut -c1-140
fi
X=$I/yolo_quads_test_raw_${M}_pseudo_x$T.json
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
L=""; for f in flip/raw_IR_${M}_pseudo_x${T}_h flip/raw_IR_${M}_pseudo_x${T}_v flip/raw_IR_${M}_pseudo_x${T}_hv scale/raw_IR_${M}_pseudo_x${T}_s1728 scale/raw_IR_${M}_pseudo_x${T}_s2112; do
  L="$L${L:+,}$I/$f.json"
done
python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips $L 2>&1 | grep -v Warning | cut -c1-150
F=$I/yolo_pseudo${M}${T}_fsa_indexed_IR_new.json
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $F ${X%.json}_al.json $(echo "$L" | tr ',' '\n' | sed 's/\.json$/_al.json/') | tail -1 | cut -c1-140
B2=$I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json; R=$O/rtdetr_style_indexed.json
PX=$I/yolo_pseudo11x_fsa_indexed_IR_new.json; P26=$I/yolo_pseudo26x_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PX"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26"; done
H=""; for i in $(seq $KH); do H="$H h$i=indexed:$F"; done
OH=$O/avg_base11nm_style12_y6r6_p4x4_26x_${M}${KH}${T}_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $OH $P $G $Q $H | tail -1 | cut -c1-110
S2=$I/avg_yfsa2_ofsa1_p2_r_rect_quads_test_IR_new.json; F0=$I/yolo_pseudo11xr3_fsa_indexed_IR_new.json; F1=$I/yolo_pseudo11xr3s1_fsa_indexed_IR_new.json
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2"; done
G="y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y y4=indexed:$Y r1=indexed:$R r2=indexed:$R r3=indexed:$R"
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26"; done
W=""; for i in 1 2 3 4; do W="$W w$i=indexed:$F0"; done; V=""; for i in 1 2 3 4; do V="$V v$i=indexed:$F1"; done
S=""; for i in $(seq $KS); do S="$S h$i=indexed:$F"; done
OS=$I/avg_solar14nm_style7_26x8_11xr34_11xr3s14_${M}${KS}${T}_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $OS $P $G $Z $W $V $S | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "hr family vs 11xr3 family:"; python3 $C $F $F0
echo "hr family vs round-1 26x family:"; python3 $C $F $P26
echo "hotspot recipe + hr x$KH vs the best's (x1.0153):"; python3 $C $OH $O/avg_base11nm_style12_y6r6_p4x4_26x_r_rect_quads_test_IR_new.json 1.0153
echo "IR solar recipe + hr x$KS vs the best's (x1.0172):"; python3 $C $OS $I/avg_solar14nm_style7_26x8_11xr34_11xr3s14_rect_quads_test_IR_new.json 1.0172
