"""Hotspot classifier scores for YOLO modules that replace merged U-Net quads."""
from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from train_hot_cls import Modules, make_model, predict
from yolo_split import merged_replacements


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--raw", default="outputs/ir/yolo_quads_test_raw.json")
    ap.add_argument("--test-root", default="test_set/test")
    ap.add_argument("--models", default="outputs/models/hot_cls")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cache, site, raw = json.load(open(args.cache)), json.load(open(args.sites)), json.load(open(args.raw))
    imgs, items = [], []
    for k in sorted(cache):
        if "/IR/" not in k or k not in raw:
            continue
        rep = merged_replacements(cache[k]["quads"], raw[k]["quads"], raw[k]["conf"])
        if not rep:
            continue
        imgs.append(cv2.imread(os.path.join(args.test_root, k.split("/", 1)[1]), cv2.IMREAD_GRAYSCALE))
        items += [(len(imgs) - 1, np.asarray(q, np.float32), 0, k) for qs in rep.values() for q in qs]
    loader = DataLoader(Modules(imgs, items, range(len(items)), train=False), batch_size=512, num_workers=4)
    p = np.zeros(len(items), np.float32)
    folds = sorted(f for f in os.listdir(args.models) if f.startswith("fold") and f.endswith(".pt"))
    for f in folds:
        ck = torch.load(os.path.join(args.models, f), map_location="cpu", weights_only=False)
        model = make_model(SimpleNamespace(**ck["args"]), args.device)
        model.load_state_dict(ck["model"])
        p += predict(model, loader, args.device) / len(folds)
    frames = {}
    for (_, q, _, k), v in zip(items, p):
        frames.setdefault(k, []).append({"points": q.tolist(), "p": round(float(v), 5)})
    json.dump({"frames": frames}, open(args.out, "w"))
    print(f"split hot_cls best: {len(items)} modules in {len(frames)} frames ({len(folds)} fold models); "
          f"p >= 0.47: {int((p >= 0.47).sum())}, 0.2-0.47: {int(((p >= 0.2) & (p < 0.47)).sum())} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
