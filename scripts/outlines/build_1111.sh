#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style
python3 src/merge_pseudo.py --model 11xs1 | cut -c1-120
X=$I/yolo_quads_test_raw_11xs1_pseudo_x.json
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips $I/flip/raw_IR_11xs1_pseudo_x_h.json,$I/flip/raw_IR_11xs1_pseudo_x_v.json,$I/flip/raw_IR_11xs1_pseudo_x_hv.json,$I/scale/raw_IR_11xs1_pseudo_x_s1152.json,$I/scale/raw_IR_11xs1_pseudo_x_s1408.json 2>&1 | grep -v Warning | cut -c1-150
S0="$I/yolo_quads_test_raw_11x_pseudo_x_al.json $I/flip/raw_IR_11x_pseudo_x_h_al.json $I/flip/raw_IR_11x_pseudo_x_v_al.json $I/flip/raw_IR_11x_pseudo_x_hv_al.json $I/scale/raw_IR_11x_pseudo_x_s1152_al.json $I/scale/raw_IR_11x_pseudo_x_s1408_al.json"
S1="${X%.json}_al.json $I/flip/raw_IR_11xs1_pseudo_x_h_al.json $I/flip/raw_IR_11xs1_pseudo_x_v_al.json $I/flip/raw_IR_11xs1_pseudo_x_hv_al.json $I/scale/raw_IR_11xs1_pseudo_x_s1152_al.json $I/scale/raw_IR_11xs1_pseudo_x_s1408_al.json"
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $I/yolo_pseudo11xs1_fsa_indexed_IR_new.json $S1 | tail -1 | cut -c1-120
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $I/yolo_pseudo11x2s_fsa_indexed_IR_new.json $S0 $S1 | tail -1 | cut -c1-120
B=$I/avg_yfsa3_mfsa2_ofsa3_rd3_r_rect_quads_test_IR_new.json; Y=$I/yolo_style4x4fsa_indexed_IR_new.json
R=$O/rtdetr_style_indexed.json; M=$O/mrcnn_style_indexed.json; PX2=$I/yolo_pseudo11x2s_fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$R"; done; for i in 1 2 3 4; do G="$G m$i=indexed:$M"; done
Q=""; for i in $(seq 8); do Q="$Q p$i=indexed:$PX2"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefam16x4_p0x8s2_r_rect_quads_test_IR_new.json $P $G $Q | tail -1 | cut -c1-110
python3 - <<'PY'
import json, os
half = {s: h for h in ("a", "b") for s in open(os.path.expanduser(f"pseudo/{h}.txt")).read().split()}
for f in ("h", "v", "hv"):
    A = json.load(open(f"outputs/ir/flip/mrcnn_eo_v2_pseudo_a_{f}.json")); B = json.load(open(f"outputs/ir/flip/mrcnn_eo_v2_pseudo_b_{f}.json"))
    out = {}
    for k in sorted(set(A) | set(B)):
        h = half.get(os.path.basename(k).rsplit(".", 1)[0])
        out[k] = B[k] if h == "a" else A[k] if h == "b" else A.get(k, B.get(k))
    json.dump(out, open(f"outputs/ir/flip/mrcnn_eo_v2_pseudo_x_{f}.json", "w"))
PY
python3 src/align_flips.py --size --plain $I/mrcnn_eo_v2_pseudo_x_quads_test_EO_al.json --flips $I/flip/mrcnn_eo_v2_pseudo_x_h.json,$I/flip/mrcnn_eo_v2_pseudo_x_v.json,$I/flip/mrcnn_eo_v2_pseudo_x_hv.json 2>&1 | grep -v Warning | cut -c1-150
python3 src/ens_indexed.py --mod EO --sites new --min 2 --out $I/mrcnn_eo_pseudo4_indexed_EO_new.json $I/mrcnn_eo_v2_pseudo_x_quads_test_EO_al.json $I/flip/mrcnn_eo_v2_pseudo_x_h_al.json $I/flip/mrcnn_eo_v2_pseudo_x_v_al.json $I/flip/mrcnn_eo_v2_pseudo_x_hv_al.json | tail -1 | cut -c1-120
E=$I/avg_obbfsa1_meofsa5_rd3m_rect_quads_test_EO_new.json; PE=$I/yolo_eo_pseudo_indexed_EO_new.json; MP4=$I/mrcnn_eo_pseudo4_indexed_EO_new.json
P=""; for i in $(seq 9); do P="$P b$i=indexed:$E"; done; Q=""; for i in $(seq 8); do Q="$Q pe$i=indexed:$PE"; done
X=""; for i in 1 2 3 4; do X="$X pm$i=indexed:$MP4"; done
python3 src/build_avg_test.py --mod EO --sites new --min-parts 9 --out $I/avg_eo9_pe8_pm4f_rect_quads_test_EO_new.json $P $Q $X | tail -1 | cut -c1-110
python3 - <<'PY'
import json      # a quad the 9+8 recipe left to the next entries stays there
p = "outputs/ir/avg_eo9_pe8_pm4f_rect_quads_test_EO_new.json"
A = json.load(open(p)); B = json.load(open("outputs/ir/avg_eo9_pe8_rect_quads_test_EO_new.json"))
for k in A:
    for i, qb in enumerate(B.get(k) or []):
        if qb is None: A[k][i] = None
json.dump(A, open(p, "w"))
PY
