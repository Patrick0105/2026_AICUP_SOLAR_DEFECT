"""Appearance embedding of every new-site module."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import timm
import torch

from predict_ism_cls import module_crop
from train_ism_cls import prep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None, help="a pretrained timm model (e.g. vit_base_patch14_dinov2.lvd142m) "
                    "instead of the hot_cls checkpoint")
    ap.add_argument("--input", choices=("gray", "color"), default="gray", help="color: the pseudo-colour crop itself")
    ap.add_argument("--model", default="outputs/models/hot_cls/fold0.pt")
    ap.add_argument("--init", default="outputs/models/ism_cls.pt", help="backbone name")
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--site", default="new", choices=("new", "old"), help="which test site's IR modules")
    ap.add_argument("--test-root", default="test_set/test")
    ap.add_argument("--dims", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="outputs/ir/module_embed_new.npz")
    args = ap.parse_args()
    if args.backbone:
        model = timm.create_model(args.backbone, pretrained=True, num_classes=0, dynamic_img_size=True,
                                  dynamic_img_pad=True)
    else:
        backbone = torch.load(args.init, map_location="cpu", weights_only=False)["backbone"]
        model = timm.create_model(backbone, pretrained=False, num_classes=2)
        model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=False)["model"])
    model = model.to(args.device).eval()

    def features(x):
        if args.backbone:
            return model(x)
        return model.forward_head(model.forward_features(x), pre_logits=True)

    def crop_input(img, q):
        if args.input == "gray":
            return prep(module_crop(img, q))
        c = cv2.cvtColor(module_crop(img, q), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        c = cv2.resize(c, (c.shape[1] * 4, c.shape[0] * 4), interpolation=cv2.INTER_LINEAR)
        c = (c - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        return torch.from_numpy(np.ascontiguousarray(c.transpose(2, 0, 1)))
    site = json.load(open(args.sites))
    cache = json.load(open(args.cache))
    keys, idx, feats = [], [], []
    for k in sorted(k for k in cache if "/IR/" in k and site.get(os.path.basename(k)) == args.site):
        img = cv2.imread(os.path.join(args.test_root, k.split("/", 1)[1]),
                         cv2.IMREAD_GRAYSCALE if args.input == "gray" else cv2.IMREAD_COLOR)
        crops = [crop_input(img, q) for q in cache[k]["quads"]]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(crops), 256):
                x = torch.stack(crops[s:s + 256]).to(args.device)
                feats.append(features(x).float().cpu().numpy())
        keys += [k] * len(crops); idx += list(range(len(crops)))
    F = np.concatenate(feats)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    U, S, Vt = np.linalg.svd(F - F.mean(0), full_matrices=False)
    E = (F - F.mean(0)) @ Vt[:args.dims].T
    np.savez_compressed(args.out, keys=np.array(keys), idx=np.array(idx), emb=E.astype(np.float32),
                        var=(S[:args.dims] ** 2 / (S ** 2).sum()).astype(np.float32))
    print(f"{len(keys)} {args.site}-site modules embedded -> {args.out}; first {args.dims} PCs keep "
          f"{(S[:args.dims] ** 2).sum() / (S ** 2).sum():.1%} of the variance")


if __name__ == "__main__":
    main()
