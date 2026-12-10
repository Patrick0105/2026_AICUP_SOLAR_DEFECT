"""One U-Net model's rectangles on every test frame of a modality."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2

from ensemble import load_models
from make_final import unet_pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.json")
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--test-root", default="test_set")
    ap.add_argument("--mod", default="IR")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    models = load_models([args.model], args.device)
    keys = [k for k in sorted(json.load(open(args.cache))) if f"/{args.mod}/" in k]
    out = {}
    for n, k in enumerate(keys):
        gray = cv2.imread(os.path.join(args.test_root, k), cv2.IMREAD_GRAYSCALE)
        out[k] = [o["points"] for o in unet_pass([*models], gray, args.mod, cfg, args.device)]
        if n % 200 == 0:
            print(f"{n}/{len(keys)} {k}: {len(out[k])} quads", flush=True)
    json.dump(out, open(args.out, "w"))
    print(f"unet test quads best: {len(keys)} frames -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
