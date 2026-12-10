"""Flip-TTA outlines for every cached test quad."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from ensemble import load_models
from tta_refine_check import VARIANTS, model_paths, tta_swap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.json")
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--test-root", default="test_set")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--variant", default=None, help="'<tta>|<IR models>' from src/tta_refine_check.py --variants, or a "
                                                    "JSON file whose 'best' names one; IR frames only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    cache = json.load(open(args.cache))
    u = cfg["unet"]
    models = {m: load_models([cfg["models"][m.lower()]], args.device) for m in ("EO", "IR")}
    tta_kw = {}
    if args.variant:
        v = json.load(open(args.variant))["best"] if args.variant.endswith(".json") else args.variant
        t, names = v.split("|")
        models["IR"] = load_models(model_paths(names), args.device)
        tta_kw = VARIANTS[t]
        print(f"IR variant {v}", flush=True)
    out, n_sw, n_q = {}, 0, 0
    keys = sorted(cache)
    for n, k in enumerate(keys):
        mod = "EO" if "/EO/" in k else "IR"
        quads = cache[k]["quads"]
        if len(quads) < 3:
            out[k] = [None] * len(quads); continue
        gray = cv2.imread(os.path.join(args.test_root, k), cv2.IMREAD_GRAYSCALE)
        side = float(np.median([min(cv2.minAreaRect(np.float32(q))[1]) for q in quads]))
        sc = float(np.clip(u["target_side"] / max(side, 1e-3), 1.0, u["max_scale"]))
        if args.variant and mod != "IR":
            out[k] = [None] * len(quads); continue
        new, k_sw = tta_swap(quads, models[mod], gray, mod, cfg, args.device, sc, **(tta_kw if mod == "IR" else {}))
        out[k] = [None if a is b else [[round(x, 2), round(y, 2)] for x, y in a] for a, b in zip(new, quads)]
        n_sw += k_sw; n_q += len(quads)
        if n % 100 == 0:
            print(f"{n}/{len(keys)} {k}: {k_sw}/{len(quads)} swapped", flush=True)
    json.dump(out, open(args.out, "w"))
    print(f"TTA quads best: {n_sw} of {n_q} test quads have a TTA outline -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
