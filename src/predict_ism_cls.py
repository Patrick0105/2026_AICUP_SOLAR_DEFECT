"""Anomaly-type probabilities for every IR module from the InfraredSolarModules classifier."""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import timm
import torch

from hot_blob import _order_tall
from train_ism_cls import CLASSES, H, W, prep


def module_crop(gray, quad):
    dst = np.float32([[0, 0], [2 * W - 1, 0], [2 * W - 1, 2 * H - 1], [0, 2 * H - 1]])
    M = cv2.getPerspectiveTransform(_order_tall(quad), dst)
    r = cv2.warpPerspective(gray, M, (2 * W, 2 * H), flags=cv2.INTER_LINEAR)
    return cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA)


def load(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = timm.create_model(ck["backbone"], pretrained=False, num_classes=len(ck["classes"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def probs(model, crops, device, batch=512):
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(crops), batch):
            x = torch.stack([prep(c) for c in crops[i:i + batch]]).to(device)
            out.append(torch.softmax(model(x).float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASSES)), np.float32)


def auc(score, pos):
    pos = np.asarray(pos, bool)
    order = np.argsort(score)
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/models/ism_cls.pt")
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--test-root", default="test_set/test")
    ap.add_argument("--train-root", default="9_16_train_set/train")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-test", default="outputs/ir/ism_probs_test.json")
    ap.add_argument("--out-train", default="outputs/ir/ism_probs_train.json")
    args = ap.parse_args()
    model = load(args.ckpt, args.device)

    cache = json.load(open(args.cache))
    res = {}
    for n, k in enumerate(sorted(k for k in cache if "/IR/" in k)):
        quads = cache[k]["quads"]
        gray = cv2.imread(os.path.join(args.test_root, k.split("/", 1)[1]), cv2.IMREAD_GRAYSCALE)
        p = probs(model, [module_crop(gray, q) for q in quads], args.device)
        res[k] = [{"points": q, "p": [round(float(v), 4) for v in row]} for q, row in zip(quads, p)]
        if n % 100 == 0:
            print(n, k, len(quads), "modules", flush=True)
    os.makedirs(os.path.dirname(args.out_test) or ".", exist_ok=True)
    json.dump({"classes": CLASSES, "frames": res}, open(args.out_test, "w"))
    allp = np.array([o["p"] for v in res.values() for o in v])
    print(f"test: {len(allp)} modules, argmax counts",
          dict(collections.Counter(CLASSES[i] for i in allp.argmax(1)).most_common()))

    rows = []
    for f in sorted(glob.glob(os.path.join(args.train_root, "IR", "label", "*.json"))):
        iid = os.path.basename(f)[:-5]
        shapes = json.load(open(f, encoding="utf-8"))["shapes"]
        gray = cv2.imread(os.path.join(args.train_root, "IR", "image", f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE)
        p = probs(model, [module_crop(gray, s["points"]) for s in shapes], args.device)
        rows += [{"iid": iid, "label": s["label"], "p": [round(float(v), 4) for v in row]}
                 for s, row in zip(shapes, p)]
    json.dump({"classes": CLASSES, "modules": rows}, open(args.out_train, "w"))
    P = np.array([r["p"] for r in rows]); hot = np.array([r["label"] == "hotspot" for r in rows])
    print(f"train: {len(rows)} modules, {hot.sum()} hotspot ground truth")
    for name, sel in (("hotspot GT", hot), ("normal", ~hot)):
        top = collections.Counter(CLASSES[i] for i in P[sel].argmax(1)).most_common(5)
        print(f"  {name:10s} argmax {dict(top)}")
    print(f"  per-class AUC for hotspot GT vs normal:")
    for c, name in enumerate(CLASSES):
        print(f"    {name:15s} {auc(P[:, c], hot):.3f}")
    print(f"best single score: anomaly (1 - No-Anomaly) AUC {auc(1 - P[:, 0], hot):.4f}")


if __name__ == "__main__":
    main()
