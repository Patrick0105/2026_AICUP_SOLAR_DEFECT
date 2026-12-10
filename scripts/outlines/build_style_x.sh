#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=outputs/ir; F=$I/flip; S=$I/scale; O=$I/style; A=""; L=""
for m in 11x:0 11x:1; do
  t=${m%%:*}; s=${m##*:}; n=IR_${t}_style_s$s
  for p in $I/yolo_quads_test_raw_${t}_style_s$s.json $F/raw_${n}_h.json $F/raw_${n}_v.json $F/raw_${n}_hv.json $S/raw_${n}_s1152.json $S/raw_${n}_s1408.json; do A="$A,$p"; done
done
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips "${A#,}" 2>&1 | grep -v Warning
for m in 11l:0 11l:1 11l:2 11l:3 11x:0 11x:1; do
  t=${m%%:*}; s=${m##*:}; n=IR_${t}_style_s$s
  for p in $I/yolo_quads_test_raw_${t}_style_s$s.json $F/raw_${n}_h.json $F/raw_${n}_v.json $F/raw_${n}_hv.json $S/raw_${n}_s1152.json $S/raw_${n}_s1408.json; do L="$L ${p%.json}_al.json"; done
done
python3 src/ens_indexed.py --mod IR --sites new --min 9 --out $I/yolo_style4x2fsa_indexed_IR_new.json $L | tail -1
B=$I/avg_yfsa3_mfsa2_ofsa3_rd3_rect_quads_test_IR_new.json; Y=$I/yolo_style4x2fsa_indexed_IR_new.json
P=""; for i in $(seq 11); do P="$P b$i=indexed:$B"; done
G=""; for i in 1 2 3 4 5 6; do G="$G y$i=indexed:$Y r$i=indexed:$O/rtdetr_style_indexed.json"; done
for i in 1 2 3 4; do G="$G m$i=indexed:$O/mrcnn_style_indexed.json"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefam16x_rect_quads_test_IR_new.json $P $G 2>&1 | tail -1
