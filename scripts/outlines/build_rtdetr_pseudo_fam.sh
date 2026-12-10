#!/usr/bin/env bash
set -euo pipefail
I=outputs/ir; R=$I/rtdetr; T=${T:?dump tag}; S=${S:-1728 2112}; H=${HALF:-}; U=${HALF:+h}
set -- $S; S1=$1; S2=$2
if [ -n "$H" ]; then
  T=$T H=$H S1=$S1 S2=$S2 python3 - <<'PY'
import json, os
T, H, S1, S2 = (os.environ[k] for k in ("T", "H", "S1", "S2"))
half = {s: h for h in "ab" for s in open(os.path.expanduser(f"pseudo_r3/{h}.txt")).read().split()}
for f in ("", "_h", "_v", "_hv", f"_s{S1}", f"_s{S2}"):
    A = json.load(open(f"outputs/ir/rtdetr/pseudo{T}_{H}{f}.json"))
    out = {k: (v if half.get(os.path.basename(k).rsplit(".", 1)[0]) != H else {"quads": [], "conf": []}) for k, v in A.items()}
    json.dump(out, open(f"outputs/ir/rtdetr/pseudo{T}_xh{f}.json", "w"))
    print(f"pseudo{T}_xh{f}.json: frames outside half {H} from model {H},",
          sum(1 for k in A if half.get(os.path.basename(k).rsplit(".", 1)[0]) not in (None, H)), "new-site frames")
PY
else
  python3 src/merge_pseudo.py --rtdetr $T --halves pseudo_r3 --names a,b --tag x --scales $S1,$S2 | cut -c1-140
fi
X=$R/pseudo${T}_x$U.json
python3 src/align_flips.py --size --plain $I/yolo_quads_test_raw_11l.json --flips $X 2>&1 | grep -v Warning | cut -c1-150
L=""; for f in _h _v _hv _s$S1 _s$S2; do L="$L${L:+,}$R/pseudo${T}_x$U$f.json"; done
python3 src/align_flips.py --size --plain ${X%.json}_al.json --flips $L 2>&1 | grep -v Warning | cut -c1-150
F=$R/pseudo${T}${U}_indexed.json
python3 src/ens_indexed.py --mod IR --sites new --min 2 --out $F ${X%.json}_al.json $(echo "$L" | tr ',' '\n' | sed 's/\.json$/_al.json/') | tail -1 | cut -c1-140
