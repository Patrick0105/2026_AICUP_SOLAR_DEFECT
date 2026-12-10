#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; KS=${KS:-4}
python3 - <<'PY'
import json, os
half = {s: h for h in ("a", "b") for s in open(os.path.expanduser(f"pseudo/{h}.txt")).read().split()}
for f in ("", "_h", "_v", "_hv"):
    A = json.load(open(f"outputs/ir/yolo_obb_test_IR_pseudo_a{f}.json")); B = json.load(open(f"outputs/ir/yolo_obb_test_IR_pseudo_b{f}.json"))
    out = {}
    for k in sorted(set(A) | set(B)):
        h = half.get(os.path.basename(k).rsplit(".", 1)[0])
        out[k] = B[k] if h == "a" else A[k] if h == "b" else A.get(k, B.get(k))
    json.dump(out, open(f"outputs/ir/yolo_obb_test_IR_pseudo_x{f}.json", "w"))
print("merged 4 IR OBB passes")
PY
X=$I/yolo_obb_test_IR_pseudo_x.json
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips ${X%.json}_h.json,${X%.json}_v.json,${X%.json}_hv.json 2>&1 | grep -v Warning | cut -c1-150
F=$I/obb_ir_pseudo_indexed_IR_new.json
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $F ${X%.json}_al.json ${X%.json}_h_al.json ${X%.json}_v_al.json ${X%.json}_hv_al.json | tail -1 | cut -c1-120
B=$I/avg_yfsa3_mfsa2_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json
R=$O/rtdetr_style_indexed.json; M=$O/mrcnn_style_indexed.json; PX=$I/yolo_pseudo11x_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done; for i in 1 2 3 4; do G="$G m$i=indexed:$M"; done
Q=""; for i in $(seq 8); do Q="$Q p$i=indexed:$PX"; done; Z=""; for i in $(seq 8); do Z="$Z o$i=indexed:$F"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefam16x4_p0x8_obb8_r_rect_quads_test_IR_new.json $P $G $Q $Z | tail -1 | cut -c1-110
S=$I/avg_yfsa2_mfsa1_ofsa1_p2_r_rect_quads_test_IR_new.json
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S"; done
G="y1=indexed:$Y y2=indexed:$Y y3=indexed:$Y y4=indexed:$Y r1=indexed:$R r2=indexed:$R r3=indexed:$R m1=indexed:$M m2=indexed:$M m3=indexed:$M"
Z=""; for i in $(seq $KS); do Z="$Z o$i=indexed:$F"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $I/avg_solar14_style10_obb${KS}_rect_quads_test_IR_new.json $P $G $Z | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "IR OBB self-training vs hotspot recipe:"; python3 $C $F $O/avg_base11_stylefam16x4_p0x8_r_rect_quads_test_IR_new.json
echo "IR OBB self-training vs IR solar recipe:"; python3 $C $F $I/avg_solar14_style10_rect_quads_test_IR_new.json
echo "hotspot recipe + OBB x8 vs best (x1.0137):"; python3 $C $O/avg_base11_stylefam16x4_p0x8_obb8_r_rect_quads_test_IR_new.json $O/avg_base11_stylefam16x4_p0x8_r_rect_quads_test_IR_new.json 1.0137
echo "IR solar recipe + OBB x$KS vs best (x1.0141):"; python3 $C $I/avg_solar14_style10_obb${KS}_rect_quads_test_IR_new.json $I/avg_solar14_style10_rect_quads_test_IR_new.json 1.0141
