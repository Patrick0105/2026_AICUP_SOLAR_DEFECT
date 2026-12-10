#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
.venv/bin/python src/lines_test_quads.py --mods IR --device cuda:0 --test-root test_set \
    --out outputs/ir/lines_quads_test_IR.json --tta outputs/ir/lines_tta_quads_test_IR.json
