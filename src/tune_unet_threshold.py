"""Choose the U-Net seed threshold t_inner of one model on its held-out fold.

Each training run calibrates the interior map differently, so the cut is fitted per
model: on a grid of t_inner values the held-out frames are scored with the training
script's metric (TIoU-matched F1) and the value with the highest (micro + macro) / 2
is reported. For the shipped weights this gives the values in configs/final.json
(unet.t_inner: EO 0.7, IR 0.9); a retrained U-Net needs its own value.

    python src/tune_unet_threshold.py --modality IR --fold 0 --ckpt outputs/models/IR_s0_last.pt
    python src/tune_unet_threshold.py --modality EO --fold 1 --ckpt outputs/models/EO_x1_last.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from dataset import split_ids
from model import UNet
from train_seg import val_metric

GRID = [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--groups", default="outputs/scene_groups.json")
    ap.add_argument("--modality", required=True, choices=["EO", "IR"])
    ap.add_argument("--fold", type=int, required=True, help="the fold held out when the model was trained")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--grid", type=float, nargs="+", default=GRID)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="", help="optional JSON with every grid point")
    a = ap.parse_args()

    _, va = split_ids(a.root, a.modality, a.groups, a.fold, a.n_folds)
    model = UNet(encoder=a.encoder, in_chans=1, out_ch=3, pretrained=False)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
    model.to(a.device)
    print(f"{a.modality} fold {a.fold}: {len(va)} held-out frames, {a.ckpt}")
    rows = []
    for t in a.grid:
        with torch.no_grad():
            micro, macro, per = val_metric(model, a.root, a.modality, va, a.device, thresholds={"t_inner": t})
        rows.append({"t_inner": t, "micro": micro, "macro": macro, "mean": (micro + macro) / 2,
                     "f1": {k: float(v[2]) for k, v in per.items()}})
        print(f"  t_inner {t:<6}  micro {micro:.4f}  macro {macro:.4f}  mean {(micro + macro) / 2:.4f}", flush=True)
    best = max(rows, key=lambda r: r["mean"])
    print(f"-> t_inner {best['t_inner']} (configs/final.json: unet.t_inner.{a.modality})")
    if a.out:
        json.dump({"ckpt": a.ckpt, "modality": a.modality, "fold": a.fold, "best": best, "grid": rows},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
