#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; K=${K:-4}
python3 - <<'PY'
import json, os
half = {s: h for h in ("a", "b") for s in open(os.path.expanduser(f"pseudo/{h}.txt")).read().split()}
for f in ("", "_h", "_v", "_hv"):
    D = {h: (json.load(open(p)) if os.path.exists(p := f"outputs/ir/rtdetr/eo_pseudo_{h}{f}.json") else None) for h in ("a", "b")}
    ref = D["a"] or D["b"]; out = {}; n = [0, 0]
    for k in ref:
        h = half.get(os.path.basename(k).rsplit(".", 1)[0])
        if h == "a":   out[k] = D["b"][k] if D["b"] else []; n[0] += D["b"] is not None
        elif h == "b": out[k] = D["a"][k] if D["a"] else []; n[1] += D["a"] is not None
        else:          out[k] = ref[k]
    json.dump(out, open(f"outputs/ir/rtdetr/eo_pseudo_x{f}.json", "w"))
    print(f"RT-DETR EO pass '{f or 'plain'}': half a from model b {n[0]}, half b from model a {n[1]}")
PY
L=""; for f in "" _h _v _hv; do L="$L,$I/rtdetr/eo_pseudo_x$f.json"; done
python3 src/align_flips.py --size --plain $I/mrcnn_eo_v2_quads_test_EO.json --flips "${L#,}" 2>&1 | grep -v Warning | cut -c1-150
F=$I/rtdetr_eo_pseudo_indexed_EO_new.json
python3 src/ens_indexed.py --mod EO --sites new --min 2 --out $F $I/rtdetr/eo_pseudo_x_al.json $I/rtdetr/eo_pseudo_x_h_al.json $I/rtdetr/eo_pseudo_x_v_al.json $I/rtdetr/eo_pseudo_x_hv_al.json | tail -1 | cut -c1-120
E=$I/avg_obbfsa1_meofsa5_rd3m_rect_quads_test_EO_new.json; PE=$I/yolo_eo_pseudo_indexed_EO_new.json; MP=$I/mrcnn_eo_pseudo_indexed_EO_new.json
P=""; for i in $(seq 9); do P="$P b$i=indexed:$E"; done; Q=""; for i in $(seq 8); do Q="$Q pe$i=indexed:$PE"; done
X=""; for i in 1 2 3 4; do X="$X pm$i=indexed:$MP"; done; Z=""; for i in $(seq $K); do Z="$Z pr$i=indexed:$F"; done
OUT=$I/avg_eo9_pe8_pm4_pr${K}_rect_quads_test_EO_new.json
python3 src/build_avg_test.py --mod EO --sites new --min-parts 9 --out $OUT $P $Q $X $Z | tail -1 | cut -c1-110
python3 - "$OUT" <<'PY'
import json, sys      # a quad the 9+8 recipe left to the next entries stays there
A = json.load(open(sys.argv[1])); B = json.load(open("outputs/ir/avg_eo9_pe8_rect_quads_test_EO_new.json"))
for k in A:
    for i, qb in enumerate(B.get(k) or []):
        if qb is None: A[k][i] = None
json.dump(A, open(sys.argv[1], "w"))
PY
C=scripts/outlines/cmpq.py
echo "RT-DETR self-training vs EO recipe:"; python3 $C $F $E
echo "RT-DETR self-training vs 11l YOLO family:"; python3 $C $F $PE
echo "recipe + RT-DETR x$K vs best (pm4, x0.9975):"; python3 $C $OUT $I/avg_eo9_pe8_pm4_rect_quads_test_EO_new.json 0.9975
