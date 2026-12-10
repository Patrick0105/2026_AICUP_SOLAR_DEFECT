#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; S=$I/style_old; K=${K:-1}; W=${W:-outputs/work/1128}; mkdir -p "$W"
A3=$I/avg3_quads_test_IR_old.json
python3 - "$A3" "$W/avg3_plain.json" <<'PY'
import json, sys
A = json.load(open(sys.argv[1]))
json.dump({k: [q for q in (v or []) if q is not None] for k, v in A.items()}, open(sys.argv[2], "w"))
PY
R=""
for N in dfine_style_x dfine_style_x_s1 dfine_style_x_s2; do
  python3 src/align_flips.py --size --plain $W/avg3_plain.json --flips $S/$N.json 2>&1 | grep -v Warning | cut -c1-150
  python3 src/align_flips.py --size --plain $S/${N}_al.json --flips $S/${N}_h.json,$S/${N}_v.json,$S/${N}_hv.json 2>&1 | grep -v Warning | cut -c1-150
  R="$R $S/${N}_al.json $S/${N}_h_al.json $S/${N}_v_al.json $S/${N}_hv_al.json"
done
F=$S/dfine_style_x3s_indexed_IR_old.json
python3 src/ens_indexed.py --mod IR --sites old --min 2 --out $F $R | tail -1 | cut -c1-140
Q=""; for i in $(seq $K); do Q="$Q d$i=indexed:$F"; done
python3 src/build_avg_test.py --mod IR --sites old --min-parts 3 --out $I/avg3_d${K}_quads_test_IR_old.json a1=indexed:$A3 a2=indexed:$A3 a3=indexed:$A3 $Q 2>&1 | tail -1 | cut -c1-110
echo "D-FINE family vs avg3:"; python3 scripts/outlines/cmpq.py $F $A3
echo "solar: avg3+d$K vs avg3 (x1.0101):"; python3 scripts/outlines/cmpq.py $I/avg3_d${K}_quads_test_IR_old.json $A3 1.0101
