#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; M=26xmix
for p in "yolo_quads_test_raw_{m}_pseudo_{h}" "flip/raw_IR_{m}_pseudo_{h}_h" "flip/raw_IR_{m}_pseudo_{h}_v" "flip/raw_IR_{m}_pseudo_{h}_hv" \
         "scale/raw_IR_{m}_pseudo_{h}_s1152" "scale/raw_IR_{m}_pseudo_{h}_s1408"; do
  a=$I/$(echo "$p" | sed 's/{m}/26xr3/; s/{h}/a/').json; b=$I/$(echo "$p" | sed 's/{m}/26x/; s/{h}/b/').json
  [ -s "$a" ] && [ -s "$b" ] || { echo "missing $a or $b"; exit 1; }
  cp "$a" "$I/$(echo "$p" | sed "s/{m}/$M/; s/{h}/a/").json"; cp "$b" "$I/$(echo "$p" | sed "s/{m}/$M/; s/{h}/b/").json"
done
python3 src/merge_pseudo.py --model $M --names a,b --tag x | cut -c1-140
X=$I/yolo_quads_test_raw_${M}_pseudo_x.json
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
L=""; for f in flip/raw_IR_${M}_pseudo_x_h flip/raw_IR_${M}_pseudo_x_v flip/raw_IR_${M}_pseudo_x_hv scale/raw_IR_${M}_pseudo_x_s1152 scale/raw_IR_${M}_pseudo_x_s1408; do
  L="$L${L:+,}$I/$f.json"
done
python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips $L 2>&1 | grep -v Warning | cut -c1-150
F=$I/yolo_pseudo${M}_fsa_indexed_IR_new.json
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $F ${X%.json}_al.json $(echo "$L" | tr ',' '\n' | sed 's/\.json$/_al.json/') | tail -1 | cut -c1-140
Y=$I/yolo_style4x4fsa_indexed_IR_new.json; R=$O/rtdetr_style_indexed.json; S2=$I/avg_yfsa2_ofsa1_p2_r_rect_quads_test_IR_new.json
P26=$I/yolo_pseudo26x_fsa_indexed_IR_new.json
F2=$I/yolo_pseudo26xr3b_fsa_indexed_IR_new.json
python3 - $F $P26 $F2 <<'PY'
import json, os, sys
half = {s: h for h in ("a", "b") for s in open(os.path.expanduser(f"pseudo/{h}.txt")).read().split()}
M, R1 = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])); out = {}; n = 0
for k in R1:
    if half.get(os.path.basename(k).rsplit(".", 1)[0]) == "b": out[k] = M[k]; n += 1
    else: out[k] = R1[k]
json.dump(out, open(sys.argv[3], "w")); print(f"{sys.argv[3]}: half b's {n} frames from round 3, the rest round 1's family")
PY
F=$F2
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2"; done
G="y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y y4=indexed:$Y r1=indexed:$R r2=indexed:$R r3=indexed:$R"
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$F"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $I/avg_solar14nm_style7_26xr3b8_rect_quads_test_IR_new.json $P $G $Z | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "family (round 3 on half b) vs round-1 26x family:"; python3 $C $F $P26
echo "IR solar recipe with the mixed family vs best (x1.017):"; python3 $C $I/avg_solar14nm_style7_26xr3b8_rect_quads_test_IR_new.json $I/avg_solar14nm_style7_26x8_rect_quads_test_IR_new.json 1.017
