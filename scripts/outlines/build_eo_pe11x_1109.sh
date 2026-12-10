#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && source .venv/bin/activate
I=outputs/ir; K=${K:-8}; TAG=${TAG:-pe8x}
python3 - <<'PY'
import json, os
half = {s: h for h in ("a", "b") for s in open(os.path.expanduser(f"pseudo/{h}.txt")).read().split()}
for f in ("", "_h", "_v", "_hv"):
    D = {}
    for h in ("a", "b"):
        p = f"outputs/ir/yolo_quads_test_EO_tiles_11x_pseudo_{h}{f}.json"
        D[h] = json.load(open(p)) if os.path.exists(p) else None
    ref = D["a"] or D["b"]
    out, n = {}, [0, 0, 0, 0]
    for k in sorted(ref):
        h = half.get(os.path.basename(k).rsplit(".", 1)[0])
        if h == "a":
            out[k] = D["b"][k] if D["b"] else []; n[0] += D["b"] is not None
        elif h == "b":
            out[k] = D["a"][k] if D["a"] else []; n[1] += D["a"] is not None
        else:
            out[k] = ref.get(k, []); n[2] += 1
    json.dump(out, open(f"outputs/ir/yolo_quads_test_EO_tiles_11x_pseudo_x{f}.json", "w"))
    print(f"11x EO pass '{f or 'plain'}': half-a frames from model b {n[0]}, half-b frames from model a {n[1]}, other {n[2]}")
PY
L=""; R=""
for f in "" _h _v _hv; do L="$L,$I/yolo_quads_test_EO_tiles_11x_pseudo_x$f.json"; R="$R $I/yolo_quads_test_EO_tiles_11x_pseudo_x${f}_al.json"; done
python3 src/align_flips.py --size --plain $I/mrcnn_eo_v2_quads_test_EO.json --flips "${L#,}" 2>&1 | grep -v Warning | head -4 | cut -c1-160
R11L=""; for f in "" _h _v _hv; do R11L="$R11L $I/yolo_quads_test_EO_tiles_11l_pseudo_x${f}_al.json"; done
python3 src/ens_indexed.py --mod EO --sites new --min 2 --out $I/yolo_eo_pseudo_lx_indexed_EO_new.json $R11L $R | tail -1 | cut -c1-140
python3 src/ens_indexed.py --mod EO --sites new --min 2 --out $I/yolo_eo_pseudo_x_indexed_EO_new.json $R | tail -1 | cut -c1-140
E=$I/avg_obbfsa1_meofsa5_rd3m_rect_quads_test_EO_new.json; PE=$I/yolo_eo_pseudo_lx_indexed_EO_new.json
P=""; for i in $(seq 9); do P="$P b$i=indexed:$E"; done; Q=""; for i in $(seq $K); do Q="$Q pe$i=indexed:$PE"; done
python3 src/build_avg_test.py --mod EO --sites new --min-parts 9 --out $I/avg_eo9_${TAG}_rect_quads_test_EO_new.json $P $Q 2>&1 | tail -1 | cut -c1-120
C=scripts/outlines/cmpq.py
echo "11x family vs 11l family:"; python3 $C $I/yolo_eo_pseudo_x_indexed_EO_new.json $I/yolo_eo_pseudo_indexed_EO_new.json
echo "11l+11x family vs 11l family:"; python3 $C $PE $I/yolo_eo_pseudo_indexed_EO_new.json
echo "11x family vs recipe:"; python3 $C $I/yolo_eo_pseudo_x_indexed_EO_new.json $E
echo "11l family vs recipe:"; python3 $C $I/yolo_eo_pseudo_indexed_EO_new.json $E
echo "new avg vs best avg (pe8):"; python3 $C $I/avg_eo9_${TAG}_rect_quads_test_EO_new.json $I/avg_eo9_pe8_rect_quads_test_EO_new.json 0.998
