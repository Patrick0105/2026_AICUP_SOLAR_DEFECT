#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
H=$1; G=${2:-0}; M=${M:-11lhr3}; IMGSZ=${IMGSZ:-1920}; N=IR_${M}_pseudo_$H; NB=IR_${M}b_pseudo_$H
Y=.venv-yolo/bin/python
WT=runs/segment/outputs/yolo/runs/$N/weights/last.pt
T="src/yolo_test_quads.py --mods IR --eo-weights x --ir-weights $WT --device 0 --test-root test_set --raw-only --boxes"
SC="$(( IMGSZ * 9 / 320 * 32 )) $(( IMGSZ * 11 / 320 * 32 ))"
CUDA_VISIBLE_DEVICES=$G $Y $T --imgsz $IMGSZ --out-dir outputs/ir --raw-name "yolo_quads_test_raw_${M}b_pseudo_$H.json" 2>&1 | tail -1
for F in h v hv; do
  CUDA_VISIBLE_DEVICES=$G $Y $T --imgsz $IMGSZ --flip $F --out-dir outputs/ir/flip --raw-name "raw_${NB}_$F.json" 2>&1 | tail -1
done
for I in $SC; do
  CUDA_VISIBLE_DEVICES=$G $Y $T --imgsz $I --out-dir outputs/ir/scale --raw-name "raw_${NB}_s$I.json" 2>&1 | tail -1
done
for o in outputs/ir/yolo_quads_test_raw_${M}b_pseudo_$H.json outputs/ir/flip/raw_${NB}_{h,v,hv}.json $(for I in $SC; do echo outputs/ir/scale/raw_${NB}_s$I.json; done); do
  [ -s "$o" ] && [ "$o" -nt "$WT" ] || { echo "missing test dump $o"; exit 1; }
done
echo "hr boxes $NB done"
