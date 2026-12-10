#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; O=$I/style; OUT=${1:-dfine_style_x}; shift || true; [ $# -gt 0 ] || set -- $OUT
R=""
for N in "$@"; do
  L=""
  for f in "" _h _v _hv; do L="$L,$O/$N$f.json"; R="$R $O/$N${f}_al.json"; done
  python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips "${L#,}" 2>&1 | grep -v Warning | cut -c1-150
done
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $O/${OUT}_indexed.json $R | tail -1
