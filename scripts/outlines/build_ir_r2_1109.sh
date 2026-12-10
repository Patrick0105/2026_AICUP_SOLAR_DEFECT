#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && source .venv/bin/activate
I=outputs/ir; W=outputs/work/1109; mkdir -p "$W"
python3 src/merge_pseudo.py --model 11x --names c,d --tag x2 | cut -c1-140
X=$I/yolo_quads_test_raw_11x_pseudo_x2.json
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips $I/flip/raw_IR_11x_pseudo_x2_h.json,$I/flip/raw_IR_11x_pseudo_x2_v.json,$I/flip/raw_IR_11x_pseudo_x2_hv.json,$I/scale/raw_IR_11x_pseudo_x2_s1152.json,$I/scale/raw_IR_11x_pseudo_x2_s1408.json 2>&1 | grep -v Warning | cut -c1-150
F=$I/yolo_pseudo11x_r2_fsa_indexed_IR_new.json
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $F ${X%.json}_al.json $I/flip/raw_IR_11x_pseudo_x2_h_al.json $I/flip/raw_IR_11x_pseudo_x2_v_al.json $I/flip/raw_IR_11x_pseudo_x2_hv_al.json $I/scale/raw_IR_11x_pseudo_x2_s1152_al.json $I/scale/raw_IR_11x_pseudo_x2_s1408_al.json | tail -1 | cut -c1-140
C=scripts/outlines/cmpq.py
echo "round 2 vs round 1 (11x):"; python3 $C $F $I/yolo_pseudo11x_fsa_indexed_IR_new.json
echo "round 2 vs hotspot recipe (best):"; python3 $C $F $I/style/avg_base11_stylefam16x4_p0x8_r_rect_quads_test_IR_new.json
echo "round 1 (11x) vs hotspot recipe (best):"; python3 $C $I/yolo_pseudo11x_fsa_indexed_IR_new.json $I/style/avg_base11_stylefam16x4_p0x8_r_rect_quads_test_IR_new.json
