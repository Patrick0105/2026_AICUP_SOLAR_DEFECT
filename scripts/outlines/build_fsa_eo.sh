#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=outputs/ir; F=$I/flip; S=$I/scale
for site in new old; do
  E="$I/yolo_obb_test_EO.json $F/obb_EO_obb_full_h_al.json $F/obb_EO_obb_full_v_al.json $F/obb_EO_obb_full_hv_al.json $S/obb_EO_obb_full_s896_al.json $S/obb_EO_obb_full_s1152_al.json"
  for s in 1 2 3; do
    E="$E $I/yolo_obb_test_EO_full_s$s.json $F/obb_EO_obb_full_s${s}_h_al.json $F/obb_EO_obb_full_s${s}_v_al.json $F/obb_EO_obb_full_s${s}_hv_al.json $S/obb_EO_obb_full_s${s}_s896_al.json $S/obb_EO_obb_full_s${s}_s1152_al.json"
  done
  python3 src/ens_indexed.py --mod EO --sites $site --min 12 --out $I/obb_ens4fsa_indexed_EO_$site.json $E | tail -1
done
ME=""
for pair in "v1_full:mrcnn_eo_v1_quads_test_EO" "v2_full:mrcnn_eo_v2_quads_test_EO" "v1_s2_full:mrcnn_eo_v1_s2_quads_test_EO" "v2_s2_full:mrcnn_eo_v2_s2_quads_test_EO" "v1_s3_full:mrcnn_eo_v1_s3_quads_test_EO" "v2_s3_full:mrcnn_eo_v2_s3_quads_test_EO"; do
  n=${pair%%:*}; pl=${pair##*:}
  ME="$ME $I/$pl.json $F/mrcnn_eo_${n}_h_al.json $F/mrcnn_eo_${n}_v_al.json $F/mrcnn_eo_${n}_hv_al.json $S/mrcnn_eo_${n}_s0.85_al.json $S/mrcnn_eo_${n}_s1.05_al.json"
done
python3 src/ens_indexed.py --mod EO --sites new,old --min 18 --out $I/mrcnn_eo_ens6fsa_indexed_EO.json $ME | tail -1
B="python3 src/build_avg_test.py"; R="python3 src/rescale_factors.py"
$B --mod EO --sites new --min-parts 3 --out $I/avg_obbfsa1_meofsa2_rect_quads_test_EO_new.json o1=indexed:$I/obb_ens4fsa_indexed_EO_new.json m1=indexed:$I/mrcnn_eo_ens6fsa_indexed_EO.json m2=indexed:$I/mrcnn_eo_ens6fsa_indexed_EO.json 2>&1 | tail -1
$B --mod EO --sites new --min-parts 1 --out $I/meofsa_only_rect_quads_test_EO_new.json m1=indexed:$I/mrcnn_eo_ens6fsa_indexed_EO.json 2>&1 | tail -1
$B --mod EO --sites old --min-parts 3 --out $I/avg_2lines_obbfsa_quads_test_EO_old.json lines=indexedfb:$I/lines_quads_test_EO.json lines2=indexedfb:$I/lines_quads_test_EO.json obbens=indexed:$I/obb_ens4fsa_indexed_EO_old.json 2>&1 | tail -1
echo "-- size factors"
for f in avg_obbfsa1_meofsa2_rect_quads_test_EO_new avg_obbfa1_meofa2_rect_quads_test_EO_new meofsa_only_rect_quads_test_EO_new meofa_only_rect_quads_test_EO_new; do
  echo -n "$f: "; $R --outline $I/$f.json --mod EO --labels solar_panel 2>&1 | tail -1
done
for f in avg_2lines_obbfsa_quads_test_EO_old avg_2lines_obbfa_quads_test_EO_old; do
  echo -n "$f crack vs plain: "; $R --outline $I/$f.json --mod EO --ref $I/avg_2lines_obbens4_quads_test_EO_old.json --labels crack 2>&1 | tail -1
  echo -n "$f old-site solar vs plain: "; $R --outline $I/$f.json --mod EO --ref $I/avg_2lines_obbens4_quads_test_EO_old.json --labels solar_panel 2>&1 | tail -1
done
