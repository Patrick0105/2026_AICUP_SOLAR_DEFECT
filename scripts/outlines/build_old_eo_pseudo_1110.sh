#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; T=${T:-11l}; K=${K:-1}; W=${W:-outputs/work/1110}; mkdir -p $W
python3 - "$T" "$W" <<'PY'
import json, os, sys
T, W = sys.argv[1], sys.argv[2]
half = {s: h for h in ("oa", "ob") for s in open(os.path.expanduser(f"pseudo/{h}.txt")).read().split()}
for f in ("", "_h", "_v", "_hv"):
    D = {}
    for h in ("oa", "ob"):
        p = f"outputs/ir/yolo_quads_test_EO_tiles_{T}_pseudo_{h}{f}.json"
        D[h] = json.load(open(p)) if os.path.exists(p) else None
    ref = D["oa"] or D["ob"]; out = {}; n = [0, 0]
    for k in ref:
        h = half.get(os.path.basename(k).rsplit(".", 1)[0])
        if h == "oa":   out[k] = D["ob"][k] if D["ob"] else []; n[0] += D["ob"] is not None
        elif h == "ob": out[k] = D["oa"][k] if D["oa"] else []; n[1] += D["oa"] is not None
        else:           out[k] = ref[k]
    json.dump(out, open(f"outputs/ir/yolo_quads_test_EO_tiles_{T}_pseudo_ox{f}.json", "w"))
    print(f"EO pass '{f or 'plain'}': half oa from model ob {n[0]}, half ob from model oa {n[1]}")
A = json.load(open("outputs/ir/avg_2lines_obbfsa_quads_test_EO_old.json"))
json.dump({k: [q for q in (v or []) if q is not None] for k, v in A.items()}, open(f"{W}/eo_old_recipe_plain.json", "w"))
PY
X=$I/yolo_quads_test_EO_tiles_${T}_pseudo_ox.json
python3 src/align_flips.py --size --plain $W/eo_old_recipe_plain.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips ${X%.json}_h.json,${X%.json}_v.json,${X%.json}_hv.json 2>&1 | grep -v Warning | cut -c1-150
F=$I/yolo_eo_pseudo_${T}_ofsa_indexed_EO_old.json
python3 src/ens_indexed.py --mod EO --sites old --min 2 --out $F ${X%.json}_al.json ${X%.json}_h_al.json ${X%.json}_v_al.json ${X%.json}_hv_al.json | tail -1 | cut -c1-140
E8=$I/avg_2lines_obbfsa_quads_test_EO_old.json
Q=""; for i in $(seq $K); do Q="$Q p$i=indexed:$F"; done
python3 src/build_avg_test.py --mod EO --sites old --min-parts 3 --out $I/avg_2lines_obbfsa_po${K}_quads_test_EO_old.json a1=indexed:$E8 a2=indexed:$E8 a3=indexed:$E8 $Q 2>&1 | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "family vs old EO recipe:"; python3 $C $F $E8
echo "recipe+family vs recipe (entry 8, x1.0142):"; python3 $C $I/avg_2lines_obbfsa_po${K}_quads_test_EO_old.json $E8 1.0142
