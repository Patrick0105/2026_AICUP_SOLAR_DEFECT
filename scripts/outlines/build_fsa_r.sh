#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=outputs/ir; F=$I/flip; S=$I/scale
L=""
for pair in "IR_11l_full:11l" "IR_11l_full_s1:11l_s1" "IR_11l_full_s2:11l_s2" "IR_11l_full_s3:11l_s3" "IR_11l_full_s4:11l_s4" "IR_11l_full_s5:11l_s5" "IR_11l_full_s6:11l_s6" "IR_11m_full_s1:11m_s1"; do
  n=${pair%%:*}; r=${pair##*:}
  L="$L $I/yolo_quads_test_raw_$r.json $F/raw_${n}_h_al.json $F/raw_${n}_v_al.json $F/raw_${n}_hv_al.json $S/raw_${n}_s1152_al.json $S/raw_${n}_s1408_al.json"
done
python3 src/ens_indexed.py --mod IR --sites new --min 25 --out $I/yolo_ens9fsa_r_indexed_IR_new.json $L $I/yolo_quads_test_raw_11x_plain_s0.json | tail -1
M="$I/mrcnn_v2_r1_quads_test_IR.json"
for pair in "v1_full:mrcnn_v1_quads_test_IR" "v1_s2_full:mrcnn_v1_s2_quads_test_IR" "v2_s2_full:mrcnn_v2_s2_quads_test_IR"; do
  n=${pair%%:*}; pl=${pair##*:}
  M="$M $I/$pl.json $F/mrcnn_${n}_h_al.json $F/mrcnn_${n}_v_al.json $F/mrcnn_${n}_hv_al.json $S/mrcnn_${n}_s1.8_al.json $S/mrcnn_${n}_s2.2_al.json"
done
python3 src/ens_indexed.py --mod IR --sites new --min 10 --out $I/mrcnn_ens4fsa_r_indexed_IR_new.json $M | tail -1
python3 src/build_avg_test.py --mod IR --sites new --min-parts 3 --out $I/avg_yfsa2_mfsa1_ofsa1_r_rect_quads_test_IR_new.json \
  y1=indexed:$I/yolo_ens9fsa_r_indexed_IR_new.json y2=indexed:$I/yolo_ens9fsa_r_indexed_IR_new.json \
  m1=indexed:$I/mrcnn_ens4fsa_r_indexed_IR_new.json o1=indexed:$I/obb_ens4fsa_indexed_IR_new.json 2>&1 | tail -1
