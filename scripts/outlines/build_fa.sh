set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
B="python3 src/build_avg_test.py"; R="python3 src/rescale_factors.py"; I=outputs/ir
$B --mod IR --sites new --min-parts 4 --out $I/avg_yfa3_mfa2_ofa3_rect_quads_test_IR_new.json y1=indexed:$I/yolo_ens9fa_indexed_IR_new.json y2=indexed:$I/yolo_ens9fa_indexed_IR_new.json y3=indexed:$I/yolo_ens9fa_indexed_IR_new.json m1=indexed:$I/mrcnn_ens4fa_indexed_IR_new.json m2=indexed:$I/mrcnn_ens4fa_indexed_IR_new.json o1=indexed:$I/obb_ens4fa_indexed_IR_new.json o2=indexed:$I/obb_ens4fa_indexed_IR_new.json o3=indexed:$I/obb_ens4fa_indexed_IR_new.json 2>&1 | tail -1
$B --mod IR --sites new --min-parts 3 --out $I/avg_yfa2_mfa1_ofa1_rect_quads_test_IR_new.json y1=indexed:$I/yolo_ens9fa_indexed_IR_new.json y2=indexed:$I/yolo_ens9fa_indexed_IR_new.json m1=indexed:$I/mrcnn_ens4fa_indexed_IR_new.json o1=indexed:$I/obb_ens4fa_indexed_IR_new.json 2>&1 | tail -1
$B --mod EO --sites new --min-parts 3 --out $I/avg_obbfa1_meofa2_rect_quads_test_EO_new.json o1=indexed:$I/obb_ens4fa_indexed_EO_new.json m1=indexed:$I/mrcnn_eo_ens6fa_indexed_EO.json m2=indexed:$I/mrcnn_eo_ens6fa_indexed_EO.json 2>&1 | tail -1
$B --mod EO --sites new --min-parts 1 --out $I/meofa_only_rect_quads_test_EO_new.json m1=indexed:$I/mrcnn_eo_ens6fa_indexed_EO.json 2>&1 | tail -1
$B --mod EO --sites old --min-parts 3 --out $I/avg_2lines_obbfa_quads_test_EO_old.json lines=indexedfb:$I/lines_quads_test_EO.json lines2=indexedfb:$I/lines_quads_test_EO.json obbens=indexed:$I/obb_ens4fa_indexed_EO_old.json 2>&1 | tail -1
echo "-- size factors (new file / current file)"
$R --outline $I/avg_yfa3_mfa2_ofa3_rect_quads_test_IR_new.json --mod IR --ref $I/tta_quads_test_best.json --labels hotspot 2>&1 | tail -1
$R --outline $I/avg_y3_m2_o3_rect_quads_test_IR_new.json --mod IR --ref $I/tta_quads_test_best.json --labels hotspot 2>&1 | tail -1
$R --outline $I/avg_yfa2_mfa1_ofa1_rect_quads_test_IR_new.json --mod IR --labels solar_panel 2>&1 | tail -1
$R --outline $I/avg_y2_m1_o1_rect_quads_test_IR_new.json --mod IR --labels solar_panel 2>&1 | tail -1
$R --outline $I/avg_obbfa1_meofa2_rect_quads_test_EO_new.json --mod EO --labels solar_panel 2>&1 | tail -1
$R --outline $I/avg_obb1_mrcnneo6x2_rect_quads_test_EO_new.json --mod EO --labels solar_panel 2>&1 | tail -1
$R --outline $I/meofa_only_rect_quads_test_EO_new.json --mod EO --labels solar_panel 2>&1 | tail -1
$R --outline $I/mrcnneo6_only_rect_quads_test_EO_new.json --mod EO --labels solar_panel 2>&1 | tail -1
$R --outline $I/avg_2lines_obbfa_quads_test_EO_old.json --mod EO --ref $I/avg_2lines_obbens4_quads_test_EO_old.json --labels crack 2>&1 | tail -1
