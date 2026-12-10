#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; S=$I/style; K=${K:-4}; NAMES=${NAMES:-dfine_eo_x}; TAG=${TAG:-de}
L=""; R=""
for N in $NAMES; do for f in "" _h _v _hv; do L="$L,$S/$N$f.json"; R="$R $S/$N${f}_al.json"; done; done
python3 src/align_flips.py --size --plain $I/mrcnn_eo_v2_quads_test_EO.json --flips "${L#,}" 2>&1 | grep -v Warning | cut -c1-150
F=$S/${TAG}_eo_indexed_EO_new.json
python3 src/ens_indexed.py --mod EO --sites new --min 2 --out $F $R | tail -1 | cut -c1-120
E=$I/avg_obbfsa1_meofsa5_rect_quads_test_EO_new.json; PE=$I/yolo_eo_pseudo_indexed_EO_new.json; MP=$I/mrcnn_eo_pseudo2m_indexed_EO_new.json
PO=$I/obb_eo_pseudor12_indexed_EO_new.json
P=""; for i in $(seq 9); do P="$P b$i=indexed:$E"; done; Q=""; for i in $(seq 8); do Q="$Q pe$i=indexed:$PE"; done
X=""; for i in 1 2 3 4; do X="$X pm$i=indexed:$MP"; done; Z=""; for i in $(seq 16); do Z="$Z po$i=indexed:$PO"; done
D=""; for i in $(seq $K); do D="$D dd$i=indexed:$F"; done
OUT=$I/avg_eo9nr_pe8_pm4m2_por1216_${TAG}${K}_rect_quads_test_EO_new.json
python3 src/build_avg_test.py --mod EO --sites new --min-parts 9 --out $OUT $P $Q $X $Z $D | tail -1 | cut -c1-110
python3 - "$OUT" <<'PY'
import json, sys      # a quad the 9+8 recipe left to the next entries stays there
A = json.load(open(sys.argv[1])); B = json.load(open("outputs/ir/avg_eo9_pe8_rect_quads_test_EO_new.json"))
for k in A:
    for i, qb in enumerate(B.get(k) or []):
        if qb is None: A[k][i] = None
json.dump(A, open(sys.argv[1], "w"))
PY
C=scripts/outlines/cmpq.py
echo "D-FINE EO family vs the EO base (OBB + Mask R-CNN):"; python3 $C $F $E
echo "D-FINE EO family vs the 11l YOLO EO family:"; python3 $C $F $PE
echo "recipe + D-FINE EO x$K vs the best's (x0.9969):"; python3 $C $OUT $I/avg_eo9nr_pe8_pm4m2_por1216_rect_quads_test_EO_new.json 0.9969
