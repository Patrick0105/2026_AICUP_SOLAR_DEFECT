#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; M=${M:?model tag}; S=${S:-1728 2112}; T=${HALF:+h}
set -- $S; S1=$1; S2=$2
if [ -n "${HALF:-}" ]; then
  M=$M S1=$S1 S2=$S2 python3 - <<'PY'
import json, os
M, S1, S2 = os.environ['M'], os.environ['S1'], os.environ['S2']
half = {s: h for h in "ab" for s in open(os.path.expanduser(f"pseudo_r3/{h}.txt")).read().split()}
P = tuple(p.replace("MM", M) for p in ("outputs/ir/yolo_quads_test_raw_MM_pseudo_{h}.json", "outputs/ir/flip/raw_IR_MM_pseudo_{h}_h.json",
     "outputs/ir/flip/raw_IR_MM_pseudo_{h}_v.json", "outputs/ir/flip/raw_IR_MM_pseudo_{h}_hv.json",
     f"outputs/ir/scale/raw_IR_MM_pseudo_{{h}}_s{S1}.json", f"outputs/ir/scale/raw_IR_MM_pseudo_{{h}}_s{S2}.json"))
for p in P:
    A = json.load(open(p.format(h="a")))
    out = {k: (v if half.get(os.path.basename(k).rsplit(".", 1)[0]) != "a" else []) for k, v in A.items()}
    json.dump(out, open(p.format(h="xh"), "w"))
    print(os.path.basename(p.format(h="xh")), "half b from model a,", sum(1 for k in A if half.get(os.path.basename(k).rsplit(".", 1)[0]) == "b"), "frames")
PY
else
  python3 src/merge_pseudo.py --model $M --names a,b --tag x --scales $S1,$S2 | cut -c1-140
fi
X=$I/yolo_quads_test_raw_${M}_pseudo_x$T.json
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
L=""; for f in flip/raw_IR_${M}_pseudo_x${T}_h flip/raw_IR_${M}_pseudo_x${T}_v flip/raw_IR_${M}_pseudo_x${T}_hv scale/raw_IR_${M}_pseudo_x${T}_s$S1 scale/raw_IR_${M}_pseudo_x${T}_s$S2; do
  L="$L${L:+,}$I/$f.json"
done
python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips $L 2>&1 | grep -v Warning | cut -c1-150
F=$I/yolo_pseudo${M}${T}_fsa_indexed_IR_new.json
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $F ${X%.json}_al.json $(echo "$L" | tr ',' '\n' | sed 's/\.json$/_al.json/') | tail -1 | cut -c1-140
