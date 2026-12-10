#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; F=$I/flip; S=$I/scale
fam() {
  local M=$1
  python3 src/merge_pseudo.py --model $M --names a,b --tag x | cut -c1-140
  local X=$I/yolo_quads_test_raw_${M}_pseudo_x.json
  python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
  local L=""; for f in flip/raw_IR_${M}_pseudo_x_h flip/raw_IR_${M}_pseudo_x_v flip/raw_IR_${M}_pseudo_x_hv scale/raw_IR_${M}_pseudo_x_s1152 scale/raw_IR_${M}_pseudo_x_s1408; do
    L="$L${L:+,}$I/$f.json"
  done
  python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips $L 2>&1 | grep -v Warning | cut -c1-150
  python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $I/yolo_pseudo${M}_fsa_indexed_IR_new.json ${X%.json}_al.json \
    $(echo "$L" | tr ',' '\n' | sed 's/\.json$/_al.json/') | tail -1 | cut -c1-140
}
group() {
  local out=$1 min=$2; shift 2
  local A="" L=""
  for pair in "$@"; do
    local n=${pair%%:*} r=${pair##*:}
    for p in $I/yolo_quads_test_raw_${r}B.json $F/raw_${n}B_h.json $F/raw_${n}B_v.json $F/raw_${n}B_hv.json $S/raw_${n}B_s1152.json $S/raw_${n}B_s1408.json; do
      A="$A,$p"; L="$L ${p%.json}_al.json"
    done
  done
  python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips "${A#,}" 2>&1 | grep -v Warning | tail -2 | cut -c1-150
  python3 src/ens_indexed.py --mod IR --sites new --min $min --out $out $L | tail -1 | cut -c1-140
}
fam 11xr3b; fam 11xr3s1b
Y9B=$I/yolo_ens9B_fsa_indexed_IR_new.json; STB=$I/yolo_style4x4B_fsa_indexed_IR_new.json
group $Y9B 27 IR_11l_full:11l IR_11l_full_s1:11l_s1 IR_11l_full_s2:11l_s2 IR_11l_full_s3:11l_s3 IR_11l_full_s4:11l_s4 IR_11l_full_s5:11l_s5 IR_11l_full_s6:11l_s6 IR_11m_full_s1:11m_s1 IR_11x_plain_s0:11x_plain_s0
group $STB 12 IR_11l_style_s0:11l_style_s0 IR_11l_style_s1:11l_style_s1 IR_11l_style_s2:11l_style_s2 IR_11l_style_s3:11l_style_s3 IR_11x_style_s0:11x_style_s0 IR_11x_style_s1:11x_style_s1 IR_11x_style_s2:11x_style_s2 IR_11x_style_s3:11x_style_s3
OB=$I/obb_ens4fsa_indexed_IR_new.json; RT=$I/rtdetr_ens1fa_indexed_IR_new.json; PS=$I/yolo_pseudo2_fsa_indexed_IR_new.json
B2B=$I/avg_yfsa3B_ofsa3_rd3_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 4 --out $B2B y1=indexed:$Y9B y2=indexed:$Y9B y3=indexed:$Y9B \
  o1=indexed:$OB o2=indexed:$OB o3=indexed:$OB r1=indexed:$RT r2=indexed:$RT r3=indexed:$RT | tail -1 | cut -c1-110
S2B=$I/avg_yfsa2B_ofsa1_p2_r_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 3 --out $S2B y1=indexed:$Y9B y2=indexed:$Y9B o1=indexed:$OB \
  p1=indexed:$PS p2=indexed:$PS | tail -1 | cut -c1-110
R=$O/rtdetr_style_indexed.json; PXB=$I/yolo_pseudo11xb_fsa_indexed_IR_new.json; P26B=$I/yolo_pseudo26xb_fsa_indexed_IR_new.json
X3B=$I/yolo_pseudo11xr3b_fsa_indexed_IR_new.json; X3S1B=$I/yolo_pseudo11xr3s1b_fsa_indexed_IR_new.json
HR=${HR:-$I/yolo_pseudo11lhr3b_fsa_indexed_IR_new.json}; HT=$(basename $HR | sed 's/^yolo_pseudo//; s/_fsa_indexed_IR_new.json$//')
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B2B"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$STB r$i=indexed:$R"; done
Q=""; for i in 1 2 3 4; do Q="$Q p$i=indexed:$PXB"; done; for i in 5 6 7 8; do Q="$Q p$i=indexed:$P26B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
OH=$O/avg_allB_hot_${HT}4_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $OH $P $G $Q $H | tail -1 | cut -c1-110
P=""; for i in $(seq 14); do P="$P s$i=indexed:$S2B"; done
G="y1=indexed:$STB y2=indexed:$STB y3=indexed:$STB y4=indexed:$STB r1=indexed:$R r2=indexed:$R r3=indexed:$R"
Z=""; for i in $(seq 8); do Z="$Z z$i=indexed:$P26B"; done
W=""; for i in 1 2 3 4; do W="$W w$i=indexed:$X3B"; done; V=""; for i in 1 2 3 4; do V="$V v$i=indexed:$X3S1B"; done
H=""; for i in 1 2 3 4; do H="$H h$i=indexed:$HR"; done
OS=$I/avg_allB_solar_${HT}4_rect_quads_test_IR_new.json
python3 src/build_avg_test.py --mod IR --sites new --min-parts 14 --out $OS $P $G $Z $W $V $H | tail -1 | cut -c1-110
C=scripts/outlines/cmpq.py
echo "9 YOLO boxes vs masks:"; python3 $C $Y9B $I/yolo_ens9fsa_r_indexed_IR_new.json
echo "style boxes vs masks:"; python3 $C $STB $I/yolo_style4x4fsa_indexed_IR_new.json
echo "11xr3 boxes vs masks:"; python3 $C $X3B $I/yolo_pseudo11xr3_fsa_indexed_IR_new.json
echo "hotspot recipe (all boxes) vs the best's (x1.0157):"; python3 $C $OH $O/avg_base11nm_style12_y6r6_p4x4b_26xb_11lhr3b4h_r_rect_quads_test_IR_new.json 1.0157
echo "solar recipe (all boxes) vs the best's (x1.0174):"; python3 $C $OS $I/avg_solar14nm_style7_26xb8_11xr34_11xr3s14_11lhr3b4h_rect_quads_test_IR_new.json 1.0174
