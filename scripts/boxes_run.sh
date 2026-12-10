#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
N=$1; TAG=$2; G=${3:-0}; IMGSZ=${4:-1280}; Y=.venv-yolo/bin/python
WT=runs/segment/outputs/yolo/runs/$N/weights/last.pt
[ -f "$WT" ] || { echo "no weights $WT"; exit 1; }
T="src/yolo_test_quads.py --mods IR --eo-weights x --ir-weights $WT --device 0 --test-root test_set --raw-only --boxes"
if [ "$IMGSZ" = 1280 ]; then SC="1152 1408"; else SC="$(( IMGSZ * 9 / 320 * 32 )) $(( IMGSZ * 11 / 320 * 32 ))"; fi
CUDA_VISIBLE_DEVICES=$G $Y $T --imgsz $IMGSZ --out-dir outputs/ir --raw-name "yolo_quads_test_raw_${TAG}B.json" 2>&1 | tail -1
for F in h v hv; do
  CUDA_VISIBLE_DEVICES=$G $Y $T --imgsz $IMGSZ --flip $F --out-dir outputs/ir/flip --raw-name "raw_${N}B_$F.json" 2>&1 | tail -1
done
for I in $SC; do
  CUDA_VISIBLE_DEVICES=$G $Y $T --imgsz $I --out-dir outputs/ir/scale --raw-name "raw_${N}B_s$I.json" 2>&1 | tail -1
done
for o in outputs/ir/yolo_quads_test_raw_${TAG}B.json outputs/ir/flip/raw_${N}B_{h,v,hv}.json $(for I in $SC; do echo outputs/ir/scale/raw_${N}B_s$I.json; done); do
  [ -s "$o" ] || { echo "missing test dump $o"; exit 1; }
done
echo "boxes $N done"
