#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-.venv/bin/python}
echo "== 1/2 variants on 150 held-out training IR frames"
$PY src/tta_refine_check.py --frames ${FRAMES:-150} --device cuda:0 --out outputs/ir/tta_variants_1023.json \
    --variants "flip4|s0;dihedral8|s0;flip4x3scales|s0;flip4|s0+rep1+rep2+rep3;flip4|s0+rep1+rep2+rep3+s0s1+swa0_swa"
echo "== 2/2 test IR outlines with the best variant"
$PY src/tta_test_quads.py --test-root test_set --device cuda:0 --variant outputs/ir/tta_variants_1023.json \
    --out outputs/ir/tta_quads_test_best.json
