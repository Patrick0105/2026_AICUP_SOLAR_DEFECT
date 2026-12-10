#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=$1; C=outputs/ir/flat/cache_new_ir.json; O=outputs/ir/style; mkdir -p $O logs
N=$O/new_ir/test/IR/image; mkdir -p $N
.venv/bin/python - <<PY
import json, os
for k in json.load(open("$C")):
    d = "$N/" + os.path.basename(k)
    if not os.path.lexists(d):
        os.symlink(os.path.abspath(os.path.join("test_set", k)), d)
PY
case "$2" in
  mrcnn*) t=${2#mrcnn}; for m in v2$t:v2 v1$t:v1; do n=${m%%:*}; a=${m##*:}
      W=outputs/models/mrcnn_style_$n.pt
      MRCNN_STYLE=1 MRCNN_ARCH=$a CUDA_VISIBLE_DEVICES=$G .venv/bin/python src/mrcnn.py train outputs/yolo/IR_full train $W 110 > logs/mrcnn_style_$n.log 2>&1 || exit 1
      sleep 30
      MRCNN_ARCH=$a CUDA_VISIBLE_DEVICES=$G .venv/bin/python src/mrcnn.py dump $W "$N/*.jpg" $O/mrcnn_$n.json test/IR/image/ 2>&1 | tail -1
      for f in h v hv; do
        MRCNN_FLIP=$f MRCNN_ARCH=$a CUDA_VISIBLE_DEVICES=$G .venv/bin/python src/mrcnn.py dump $W "$N/*.jpg" $O/mrcnn_${n}_$f.json test/IR/image/ 2>&1 | tail -1
      done
      for S in 1.8:922:1152 2.2:1126:1408; do s=${S%%:*}; r=${S#*:}; mn=${r%%:*}; mx=${r##*:}
        MRCNN_ARCH=$a MRCNN_SCALE=$s MRCNN_MIN=$mn MRCNN_MAX=$mx CUDA_VISIBLE_DEVICES=$G .venv/bin/python src/mrcnn.py dump $W "$N/*.jpg" $O/mrcnn_${n}_s$s.json test/IR/image/ 2>&1 | tail -1
      done
    done ;;
  rtdetrx*) z=${2#rtdetrx}; n=IR_rtdetrx_style$z
    CUDA_VISIBLE_DEVICES=$G .venv-yolo/bin/python src/yolo_style_train.py --rtdetr --weights rtdetr-x.pt --batch 8 --adamw --workers 5 --resume \
      --data outputs/yolo/IR_full/data.yaml --seed $z --name $n --device 0 >> logs/$n.log 2>&1 || exit 1
    sleep 30
    W=runs/detect/outputs/yolo/runs/$n/weights/best.pt
    for f in "" h v hv; do
      CUDA_VISIBLE_DEVICES=$G .venv-yolo/bin/python src/rtdetr_infer.py --weights $W --frames test --test-root $O/new_ir --cache $C --device 0 ${f:+--flip $f} \
        --out $O/rtdetrx$z${f:+_$f}.json 2>&1 | tail -1
    done ;;
  rtdetr*) t=${2#rtdetr}
    CUDA_VISIBLE_DEVICES=$G .venv-yolo/bin/python src/yolo_style_train.py --rtdetr --data outputs/yolo/IR_full/data.yaml --seed ${t:-0} --name IR_rtdetr_style$t --device 0 > logs/rtdetr_style$t.log 2>&1 || exit 1
    sleep 30
    W=runs/detect/outputs/yolo/runs/IR_rtdetr_style$t/weights/best.pt
    for f in "" h v hv; do
      CUDA_VISIBLE_DEVICES=$G .venv-yolo/bin/python src/rtdetr_infer.py --weights $W --frames test --test-root $O/new_ir --cache $C --device 0 ${f:+--flip $f} \
        --out $O/rtdetr$t${f:+_$f}.json 2>&1 | tail -1
    done ;;
  obb*) z=${2#obb}; n=IR_obb_style_s$z
    CUDA_VISIBLE_DEVICES=$G .venv-yolo/bin/python src/yolo_style_train.py --obb --data outputs/yolo/IR_obb_full/data.yaml --seed $z --name $n --device 0 > logs/$n.log 2>&1 || exit 1
    sleep 30
    W=runs/obb/outputs/yolo/runs/$n/weights/last.pt
    T="src/yolo_obb_infer.py --mod IR --weights $W --frames test --test-root $O/new_ir --cache $C --device $G"
    .venv-yolo/bin/python $T --out $O/obb_s$z.json 2>&1 | tail -1
    for f in h v hv; do .venv-yolo/bin/python $T --flip $f --out $O/obb_s${z}_$f.json 2>&1 | tail -1; done
    for I in 1152 1408; do .venv-yolo/bin/python $T --imgsz $I --out $O/obb_s${z}_s$I.json 2>&1 | tail -1; done ;;
esac
echo "style family $2 done"
