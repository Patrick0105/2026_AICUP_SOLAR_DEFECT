#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=outputs/ir; F=$I/flip; S=$I/scale; A=""; L=""; TAG=${TAG:-}
for s in "$@"; do
  n=IR_11l_style_s$s
  for p in $I/yolo_quads_test_raw_11l_style_s$s.json $F/raw_${n}_h.json $F/raw_${n}_v.json $F/raw_${n}_hv.json $S/raw_${n}_s1152.json $S/raw_${n}_s1408.json; do
    A="$A,$p"; L="$L ${p%.json}_al.json"
  done
done
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips "${A#,}" 2>&1 | grep -v Warning
python3 src/ens_indexed.py --mod IR --sites new --min 6 --out $I/yolo_style${TAG:-}fsa_indexed_IR_new.json $L | tail -1
R=$I/avg_yfsa3_mfsa2_ofsa3_rd3_rect_quads_test_IR_new.json; T=$I/yolo_style${TAG:-}fsa_indexed_IR_new.json
P=""
for i in 1 2 3 4 5 6 7 8 9 10 11; do P="$P b$i=indexed:$R"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $I/avg_base11_style${TAG:-3}_rect_quads_test_IR_new.json $P \
  s1=indexed:$T s2=indexed:$T s3=indexed:$T 2>&1 | tail -1
