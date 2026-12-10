#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
G=${1:-0}; PY=.venv/bin/python; ok=0
while read -r tag bb seed up; do
  [ -z "$tag" ] && continue
  o=outputs/ir/pvf10_probs_new_$tag.json
  [ -s "$o" ] && { echo "$tag done before"; ok=$((ok + 1)); continue; }
  echo "== $tag $bb seed $seed up $up $(date '+%m/%d %H:%M')"
  CUDA_VISIBLE_DEVICES=$G $PY src/train_pvf10_cls.py --backbone "$bb" --seed "$seed" --up "$up" --tta --skip-groups --device cuda:0 \
    --out-model outputs/models/pvf10_$tag.pt --out-probs "$o" 2>&1 | grep -v -i warn | tail -n 6
  [ -s "$o" ] && ok=$((ok + 1))
done <<'L'
ct_s0 convnext_tiny.fb_in22k_ft_in1k 0 2
ct_s1u3 convnext_tiny.fb_in22k_ft_in1k 1 3
cs_s0 convnext_small.fb_in22k_ft_in1k 0 2
cs_s1u3 convnext_small.fb_in22k_ft_in1k 1 3
e2s_s0u3 tf_efficientnetv2_s.in21k_ft_in1k 0 3
r50_s0u3 resnet50.a1_in1k 0 3
cb_s0 convnext_base.fb_in22k_ft_in1k 0 2
L
echo "pvf10 ensemble: $ok models"
[ "$ok" -ge 3 ]
