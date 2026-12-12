#!/usr/bin/env bash
# Training from the organisers' data: scene groups and folds, the two U-Net models,
# the InfraredSolarModules classifier and the old-site hotspot classifier, then the U-Net
# cache and the module features used by the final configuration.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}
DEVICE=${DEVICE:-cuda:0}
TEST=${TEST_ROOT:-9_30_test_set}
CACHE=${CACHE:-outputs/final_cache.json}
$PY src/scene_groups.py --root 9_16_train_set/train --out outputs/scene_groups.json
$PY src/folds.py --root 9_16_train_set/train --groups outputs/scene_groups.json --out outputs/folds.json
$PY src/train_seg.py --modality EO --fold 1 --encoder resnet34 --batch 6 --epochs 60 --lr 1.5e-4 \
    --wd 1e-4 --workers 4 --val-every 15 --val-limit 60 --seed 0 --no-scale-norm --tag EO_x1 --device "$DEVICE"
$PY src/train_seg.py --modality IR --fold 0 --encoder resnet34 --batch 8 --epochs 60 --lr 3e-4 \
    --wd 1e-4 --workers 5 --val-every 10 --val-limit 60 --seed 0 --tag IR_s0 --device "$DEVICE"
# t_inner of each U-Net on its held-out fold: the shipped weights give EO 0.7, IR 0.9 (unet.t_inner in
# configs/stage1.json and configs/final.json); for retrained models set those two values to the printed ones
$PY src/tune_unet_threshold.py --modality EO --fold 1 --ckpt outputs/models/EO_x1_last.pt --device "$DEVICE" \
    --out outputs/models/EO_x1_t_inner.json
$PY src/tune_unet_threshold.py --modality IR --fold 0 --ckpt outputs/models/IR_s0_last.pt --device "$DEVICE" \
    --out outputs/models/IR_s0_t_inner.json
$PY src/train_ism_cls.py --root external/InfraredSolarModules/InfraredSolarModules \
    --backbone convnext_tiny.fb_in22k_ft_in1k --epochs 30 --batch 128 --lr 2e-4 --val-frac 0.15 --seed 0 \
    --device "$DEVICE" --out outputs/models/ism_cls.pt
$PY src/train_hot_cls.py --train-root 9_16_train_set/train --init outputs/models/ism_cls.pt \
    --test-root "$TEST/test" --device "$DEVICE"
rm -f "$CACHE"
$PY src/make_final.py --config configs/stage1.json --test-root "$TEST/test" --test-images "$TEST/test_images.csv" \
    --device "$DEVICE" --cache "$CACHE" --out outputs/stage1_submission.json
$PY src/predict_ism_cls.py --ckpt outputs/models/ism_cls.pt --cache "$CACHE" --test-root "$TEST/test" \
    --train-root 9_16_train_set/train --device "$DEVICE" --out-test outputs/ir/ism_probs_test.json \
    --out-train outputs/ir/ism_probs_train.json
$PY src/site_map.py --test-root "$TEST/test" --test-images "$TEST/test_images.csv" --out outputs/ir/sites.json
$PY src/embed_modules.py --model outputs/models/hot_cls/fold0.pt --init outputs/models/ism_cls.pt --cache "$CACHE" \
    --sites outputs/ir/sites.json --test-root "$TEST/test" --device "$DEVICE" --out outputs/ir/module_embed_new.npz
$PY src/module_rarity.py --emb outputs/ir/module_embed_new.npz --out outputs/ir/module_rarity_new.npz
