#!/usr/bin/env bash
# Rebuild the two final new-site IR outline recipes (hotspot and solar_panel) from the per-family
# indexed outline files in outputs/ir, and compare them with the recipe files used by configs/final.json.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}
I=outputs/ir; O=$I/style; T=${OUT_DIR:-outputs/rebuild}; mkdir -p "$T"
keep() {
  $PY - "$1" "$2" <<'PY'
import json, sys
A = json.load(open(sys.argv[1])); B = json.load(open(sys.argv[2])); n = 0
for k in A:
    for i, qb in enumerate(B.get(k) or []):
        if qb is None and A[k][i] is not None: A[k][i] = None; n += 1
json.dump(A, open(sys.argv[1], "w")); print(f"coverage kept to the base recipe: {n} quad(s)")
PY
}
rep() { local s=""; for i in $(seq "$2"); do s="$s $1$i=indexed:$3"; done; echo "$s"; }

# hotspot recipe: 11 x base average, then the family members with their repeat counts
R=$O/rtdetr_style_indexed.json; D=$O/dfine_style_x3s_indexed.json; E16=$O/deimv2_style_x1600_indexed.json
D19=$O/dfine_style_x1920_indexed.json; D22=$O/dfine_style_x2240_indexed.json; D25=$O/dfine_style_x2560_indexed.json
D32=$O/dfine_style_x3200_indexed.json; RM5=$O/rtdetr_ms5_indexed.json; RMS=$O/rtdetr_ms2_indexed.json
Y=$I/yolo_style4x4fsa_indexed_IR_new.json; STB=$I/yolo_style4x4B_fsa_indexed_IR_new.json
PXB=$I/yolo_pseudo11xb_fsa_indexed_IR_new.json; P26B=$I/yolo_pseudo26xb_fsa_indexed_IR_new.json
HR=$I/yolo_pseudo11lhr3b_fsa_indexed_IR_new.json; X3B=$I/yolo_pseudo11xr3b_fsa_indexed_IR_new.json
X3S1B=$I/yolo_pseudo11xr3s1b_fsa_indexed_IR_new.json
NAME_H=avg_base11nm_style48_y6r12d18e16x6d19x6t56q6f25x6f32x6_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json
$PY src/build_avg_test.py --mod IR --sites new --min-parts 11 --out "$T/$NAME_H" \
  $(rep b 11 $I/avg_yfsa3_ofsa3_rd3_r_rect_quads_test_IR_new.json) $(rep y 6 $Y) $(rep r 12 $R) $(rep d 18 $D) \
  $(rep n 6 $E16) $(rep m 6 $D19) $(rep t 6 $RM5) $(rep q 6 $D22) $(rep f 6 $D25) $(rep k 6 $D32) \
  $(rep p 4 $PXB) $(for i in 5 6 7 8; do echo -n " p$i=indexed:$P26B"; done) $(rep h 4 $HR) | tail -1
keep "$T/$NAME_H" $O/avg_base11nm_style48_y6r12d18e16x6d19x6t56q6_p4x4b_26xb_11lhr3b4_r_rect_quads_test_IR_new.json

# solar_panel recipe
NAME_S=avg_allB_solar_r6d12e16x6d19x12t6d22x12f25x6_11lhr3b4_rect_quads_test_IR_new.json
$PY src/build_avg_test.py --mod IR --sites new --min-parts 14 --out "$T/$NAME_S" \
  $(rep s 14 $I/avg_yfsa2B_ofsa1_p2_r_rect_quads_test_IR_new.json) $(rep y 4 $STB) $(rep r 6 $R) $(rep d 12 $D) \
  $(rep n 6 $E16) $(rep m 12 $D19) $(rep t 6 $RMS) $(rep q 12 $D22) $(rep f 6 $D25) $(rep z 8 $P26B) \
  $(rep w 4 $X3B) $(rep v 4 $X3S1B) $(rep h 4 $HR) | tail -1
keep "$T/$NAME_S" $I/avg_allB_solar_r6d12e16x6d19x12t6d22x12_11lhr3b4_rect_quads_test_IR_new.json

cmp "$T/$NAME_H" $O/$NAME_H && echo "hotspot recipe: identical to $O/$NAME_H"
cmp "$T/$NAME_S" $I/$NAME_S && echo "solar_panel recipe: identical to $I/$NAME_S"
