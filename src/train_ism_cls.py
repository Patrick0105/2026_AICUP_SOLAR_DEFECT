"""Module anomaly-type classifier trained on InfraredSolarModules."""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

CLASSES = ["No-Anomaly", "Cell", "Cell-Multi", "Hot-Spot", "Hot-Spot-Multi", "Diode", "Diode-Multi",
           "Offline-Module", "Shadowing", "Soiling", "Vegetation", "Cracking"]
W, H, UP = 24, 40, 4
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def stretch(g, min_range=40.0):
    g = g.astype(np.float32)
    lo = float(np.percentile(g, 1))
    hi = max(float(np.percentile(g, 99.5)), lo + min_range)
    return np.clip((g - lo) / (hi - lo), 0.0, 1.0)


def to_input(x):
    x = cv2.resize(x, (W * UP, H * UP), interpolation=cv2.INTER_LINEAR)
    x = (np.repeat(x[:, :, None], 3, axis=2) - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def prep(g):
    return to_input(stretch(g))


class Crops(Dataset):
    def __init__(self, X, y, train, seed=0):
        self.X, self.y, self.train = X, y, train
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = stretch(self.X[i])
        if self.train:
            r = self.rng
            if r.rand() < 0.5: x = x[:, ::-1]
            if r.rand() < 0.5: x = x[::-1]
            if r.rand() < 0.5:
                c = np.quantile(x, r.uniform(0.85, 0.99))
                x = np.clip(x / max(c, 1e-3), 0, 1)
            if r.rand() < 0.8: x = np.clip(x, 0, 1) ** r.uniform(0.7, 1.4)
            if r.rand() < 0.3: x = cv2.GaussianBlur(x, (3, 3), r.uniform(0.3, 0.9))
            if r.rand() < 0.5: x = np.clip(x + r.normal(0, r.uniform(0, 0.03), x.shape), 0, 1)
            x = np.ascontiguousarray(x, np.float32)
        return to_input(x), int(self.y[i])


def worker_init(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.RandomState(info.seed % (2 ** 32))


def load(root):
    meta = json.load(open(os.path.join(root, "module_metadata.json")))
    X, y = [], []
    for k in sorted(meta, key=int):
        g = cv2.imread(os.path.join(root, meta[k]["image_filepath"]), cv2.IMREAD_GRAYSCALE)
        if g.shape != (H, W):
            g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        X.append(g)
        y.append(CLASSES.index(meta[k]["anomaly_class"]))
    return np.stack(X), np.array(y)


def predict(model, loader, device):
    model.eval()
    ps = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _ in loader:
            ps.append(torch.softmax(model(x.to(device)).float(), 1).cpu().numpy())
    model.train()
    return np.concatenate(ps)


def report(p, y):
    pred = p.argmax(1)
    f1s = []
    lines = []
    for c, name in enumerate(CLASSES):
        tp = int(((pred == c) & (y == c)).sum()); n = int((y == c).sum()); m = int((pred == c).sum())
        P = tp / max(m, 1); R = tp / max(n, 1); f = 2 * P * R / max(P + R, 1e-9)
        f1s.append(f)
        lines.append(f"  {name:15s} n {n:5d}  P {P:.3f}  R {R:.3f}  F1 {f:.3f}")
    anom = 1 - p[:, 0]
    yb = (y != 0)
    order = np.argsort(anom)
    ranks = np.empty(len(anom)); ranks[order] = np.arange(1, len(anom) + 1)
    auc = (ranks[yb].sum() - yb.sum() * (yb.sum() + 1) / 2) / max(yb.sum() * (~yb).sum(), 1)
    return float((pred == y).mean()), float(np.mean(f1s)), float(auc), lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="external/InfraredSolarModules/InfraredSolarModules")
    ap.add_argument("--backbone", default="convnext_tiny.fb_in22k_ft_in1k")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--val-frac", type=float, default=0.15, help="0 trains on everything")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="outputs/models/ism_cls.pt")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    X, y = load(args.root)
    rng = np.random.RandomState(args.seed)
    va = np.concatenate([rng.permutation(np.where(y == c)[0])[:int(round(args.val_frac * (y == c).sum()))]
                         for c in range(len(CLASSES))]).astype(int)
    tr = np.setdiff1d(np.arange(len(y)), va)
    print(f"InfraredSolarModules: {len(y)} crops | train {len(tr)} | val {len(va)} | {args.backbone}", flush=True)

    freq = np.bincount(y[tr], minlength=len(CLASSES)).astype(np.float64)
    w = (freq ** -0.5)[y[tr]]
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(tr), replacement=True)
    dl = DataLoader(Crops(X[tr], y[tr], True, args.seed), batch_size=args.batch, sampler=sampler,
                    num_workers=6, worker_init_fn=worker_init, pin_memory=True, drop_last=True)
    vl = DataLoader(Crops(X[va], y[va], False), batch_size=256, num_workers=4) if len(va) else None

    model = timm.create_model(args.backbone, pretrained=True, num_classes=len(CLASSES)).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, pct_start=0.1,
                                                total_steps=args.epochs * len(dl))
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(args.device, non_blocking=True), yb.to(args.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(xb).float(), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += float(loss.detach())
        line = f"ep {ep:2d}/{args.epochs} loss {tot / len(dl):.4f} {time.time() - t0:5.0f}s"
        if vl is not None and (ep % 5 == 0 or ep == args.epochs):
            acc, mf1, auc, _ = report(predict(model, vl, args.device), y[va])
            line += f" | val acc {acc:.4f} macro-F1 {mf1:.4f} anomaly AUC {auc:.4f}"
        print(line, flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "backbone": args.backbone, "classes": CLASSES,
                "args": vars(args)}, args.out)
    if vl is not None:
        acc, mf1, auc, lines = report(predict(model, vl, args.device), y[va])
        print("\n".join(lines))
        print(f"FINAL val acc {acc:.4f}  macro-F1 {mf1:.4f}  anomaly-vs-normal AUC {auc:.4f}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
