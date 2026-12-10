#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && source .venv/bin/activate
I=outputs/ir; W=outputs/work/1109; M=${M:-11l}; K=${K:-1}; mkdir -p "$W"
python3 - "$M" <<'PY'
import json, os, sys
M = sys.argv[1]
half = {s: h for h in ("oa", "ob") for s in open(os.path.expanduser(f"pseudo/{h}.txt")).read().split()}
P = ("outputs/ir/yolo_quads_test_raw_{m}_pseudo_{h}.json", "outputs/ir/flip/raw_IR_{m}_pseudo_{h}_h.json",
     "outputs/ir/flip/raw_IR_{m}_pseudo_{h}_v.json", "outputs/ir/flip/raw_IR_{m}_pseudo_{h}_hv.json",
     "outputs/ir/scale/raw_IR_{m}_pseudo_{h}_s1152.json", "outputs/ir/scale/raw_IR_{m}_pseudo_{h}_s1408.json")
for p in P:
    D = {h: (json.load(open(p.format(m=M, h=h))) if os.path.exists(p.format(m=M, h=h)) else None) for h in ("oa", "ob")}
    ref = D["oa"] or D["ob"]; out = {}; n = [0, 0]
    for k in ref:
        h = half.get(os.path.basename(k).rsplit(".", 1)[0])
        if h == "oa":   out[k] = D["ob"][k] if D["ob"] else []; n[0] += D["ob"] is not None
        elif h == "ob": out[k] = D["oa"][k] if D["oa"] else []; n[1] += D["oa"] is not None
        else:           out[k] = ref[k]
    json.dump(out, open(p.format(m=M, h="ox"), "w"))
    print(f"{os.path.basename(p.format(m=M, h='ox'))}: half oa from model ob {n[0]}, half ob from model oa {n[1]}")
# the old-site solar recipe as a plain dump (indexed -> list of present quads) to align the family's position onto
A = json.load(open("outputs/ir/avg3_quads_test_IR_old.json"))
json.dump({k: [q for q in (v or []) if q is not None] for k, v in A.items()}, open(os.path.expanduser("outputs/work/1109/avg3_plain.json"), "w"))
PY
X=$I/yolo_quads_test_raw_${M}_pseudo_ox.json
python3 src/align_flips.py --size --plain $W/avg3_plain.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips $I/flip/raw_IR_${M}_pseudo_ox_h.json,$I/flip/raw_IR_${M}_pseudo_ox_v.json,$I/flip/raw_IR_${M}_pseudo_ox_hv.json,$I/scale/raw_IR_${M}_pseudo_ox_s1152.json,$I/scale/raw_IR_${M}_pseudo_ox_s1408.json 2>&1 | grep -v Warning | cut -c1-150
python3 src/ens_indexed.py --mod IR --sites old --min 2 --out $I/yolo_pseudo${M}_ofsa_indexed_IR_old.json ${X%.json}_al.json $I/flip/raw_IR_${M}_pseudo_ox_h_al.json $I/flip/raw_IR_${M}_pseudo_ox_v_al.json $I/flip/raw_IR_${M}_pseudo_ox_hv_al.json $I/scale/raw_IR_${M}_pseudo_ox_s1152_al.json $I/scale/raw_IR_${M}_pseudo_ox_s1408_al.json | tail -1 | cut -c1-140
F=$I/yolo_pseudo${M}_ofsa_indexed_IR_old.json; A3=$I/avg3_quads_test_IR_old.json; A5=$I/avg5_old_hot_quads_test_IR.json
Q=""; for i in $(seq $K); do Q="$Q p$i=indexed:$F"; done
python3 src/build_avg_test.py --mod IR --sites old --min-parts 3 --out $I/avg3_po${K}_quads_test_IR_old.json a1=indexed:$A3 a2=indexed:$A3 a3=indexed:$A3 $Q 2>&1 | tail -1 | cut -c1-110
python3 src/build_avg_test.py --mod IR --sites old --min-parts 4 --out $I/avg5h_po${K}_quads_test_IR_old.json a1=indexed:$A5 a2=indexed:$A5 a3=indexed:$A5 a4=indexed:$A5 $Q 2>&1 | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "family vs avg3:"; python3 $C $F $A3
echo "plain YOLO family (yolo_ens9_indexed_IR_old) vs avg3, for scale:"; [ -f $I/yolo_ens9_indexed_IR_old.json ] && python3 $C $I/yolo_ens9_indexed_IR_old.json $A3
echo "solar: avg3+po$K vs avg3 (entry 7, x1.0101):"; python3 $C $I/avg3_po${K}_quads_test_IR_old.json $A3 1.0101
echo "hotspot: avg5h+po$K vs avg5 (entry 3, x0.9916):"; python3 $C $I/avg5h_po${K}_quads_test_IR_old.json $A5 0.9916
echo "hotspot fallback: avg3+po$K vs avg3 (entry 4, x1.0):"; python3 $C $I/avg3_po${K}_quads_test_IR_old.json $A3 1.0
