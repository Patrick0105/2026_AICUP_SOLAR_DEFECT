#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-.venv/bin/python}
export HF_HUB_OFFLINE=1
COMMON="--folds outputs/folds_groups.json --epochs ${EPOCHS:-8} --res-aug 0.4 --test-root test_set/test"
run() {
  local n=$1 d=$2; shift 2
  echo "== $n on $d"
  $PY src/train_hot_cls.py $COMMON --device "$d" --out-models "outputs/models/hot_cls_v2/$n" \
      --out-test "outputs/ir/hot_cls_v2_${n}_test.json" --out-oof "outputs/ir/hot_cls_v2_${n}_oof.json" "$@" \
      > "logs/hot_cls_v2_$n.log" 2>&1
  local c=$?; grep -E "out-of-fold|held-out AUC" "logs/hot_cls_v2_$n.log" | tail -5; return $c
}
( run ism_s0 cuda:0 --seed 0 && run cnx cuda:0 --seed 0 --timm-pretrained convnext_tiny.fb_in22k_ft_in1k ) & A=$!
( run ism_s1 cuda:1 --seed 1 && run dino cuda:1 --seed 0 --lr 5e-5 --timm-pretrained vit_base_patch14_dinov2.lvd142m ) & B=$!
wait $A; ca=$?; wait $B; cb=$?
echo "chains: cuda:0 exit $ca, cuda:1 exit $cb"
ok=""
for n in ism_s0 cnx ism_s1 dino; do [ -f "outputs/ir/hot_cls_v2_${n}_test.json" ] && ok="$ok,$n"; done
[ -n "$ok" ] || { echo "Error: no variant finished"; exit 1; }
$PY src/old_cls_candidates.py --variants "${ok#,}" --out outputs/ir/old_cls_v2.json
