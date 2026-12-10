#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=outputs/ir; O=$I/style; L=""; R=""
for t in "$@"; do for f in "" _h _v _hv; do L="$L,$O/rtdetr$t$f.json"; R="$R $O/rtdetr$t${f}_al.json"; done; done
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips "${L#,}" 2>&1 | grep -v Warning | tail -n 1
python3 src/ens_indexed.py --mod IR --sites new --min $((2 * $#)) --out $O/rtdetr_style${#}s_indexed.json $R | tail -n 1
B=$I/avg_yfsa3_mfsa2_ofsa3_rd3_rect_quads_test_IR_new.json; Y=$I/yolo_style4fsa_indexed_IR_new.json
P=""; for i in 1 2 3 4 5 6 7 8 9 10 11; do P="$P b$i=indexed:$B"; done
Q=""; for i in 1 2 3 4 5 6; do Q="$Q y$i=indexed:$Y r$i=indexed:$O/rtdetr_style${#}s_indexed.json"; done
for i in 1 2 3 4; do Q="$Q m$i=indexed:$O/mrcnn_style_indexed.json"; done
python3 src/build_avg_test.py --mod IR --sites new --min-parts 11 --out $O/avg_base11_stylefam16r${#}_rect_quads_test_IR_new.json $P $Q 2>&1 | tail -n 1
