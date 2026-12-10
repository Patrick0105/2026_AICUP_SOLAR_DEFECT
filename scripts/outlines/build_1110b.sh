#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir
python3 - <<'PY'
import json, os
half = {s: h for h in ("a", "b") for s in open(os.path.expanduser(f"pseudo/{h}.txt")).read().split()}
A = json.load(open("outputs/ir/mrcnn_eo_v2_pseudo_a_quads_test_EO.json")); B = json.load(open("outputs/ir/mrcnn_eo_v2_pseudo_b_quads_test_EO.json"))
out = {}
for k in sorted(set(A) | set(B)):
    h = half.get(os.path.basename(k).rsplit(".", 1)[0])
    out[k] = B[k] if h == "a" else A[k] if h == "b" else A.get(k, B.get(k))
json.dump(out, open("outputs/ir/mrcnn_eo_v2_pseudo_x_quads_test_EO.json", "w"))
PY
python3 src/align_flips.py --size --plain $I/mrcnn_eo_v2_quads_test_EO.json --flips $I/mrcnn_eo_v2_pseudo_x_quads_test_EO.json
python3 src/ens_indexed.py --mod EO --sites new --min 1 --out $I/mrcnn_eo_pseudo_indexed_EO_new.json $I/mrcnn_eo_v2_pseudo_x_quads_test_EO_al.json
E=$I/avg_obbfsa1_meofsa5_rd3m_rect_quads_test_EO_new.json; PE=$I/yolo_eo_pseudo_indexed_EO_new.json; MP=$I/mrcnn_eo_pseudo_indexed_EO_new.json
P=""; for i in $(seq 9); do P="$P b$i=indexed:$E"; done; Q=""; for i in $(seq 8); do Q="$Q pe$i=indexed:$PE"; done
X=""; for i in 1 2 3 4; do X="$X pm$i=indexed:$MP"; done
python3 src/build_avg_test.py --mod EO --sites new --min-parts 9 --out $I/avg_eo9_pe8_pm4_rect_quads_test_EO_new.json $P $Q $X
python3 - <<'PY'
import json      # a quad the 9+8 recipe left to the next entries stays there
p = "outputs/ir/avg_eo9_pe8_pm4_rect_quads_test_EO_new.json"
A = json.load(open(p)); B = json.load(open("outputs/ir/avg_eo9_pe8_rect_quads_test_EO_new.json"))
for k in A:
    for i, qb in enumerate(B.get(k) or []):
        if qb is None: A[k][i] = None
json.dump(A, open(p, "w"))
PY
