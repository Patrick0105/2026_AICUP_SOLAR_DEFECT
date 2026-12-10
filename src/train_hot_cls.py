"""Module hotspot classifier trained on the training labels (old site)."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from predict_ism_cls import module_crop
from train_ism_cls import stretch, to_input


def load_training(root):
    imgs, items = [], []
    for f in sorted(glob.glob(os.path.join(root, "IR", "label", "*.json"))):
        iid = os.path.basename(f)[:-5]
        gray = cv2.imread(os.path.join(root, "IR", "image", f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        imgs.append(gray)
        for s in json.load(open(f, encoding="utf-8"))["shapes"]:
            if s["label"] in ("solar_panel", "hotspot") and len(s["points"]) >= 3:
                items.append((len(imgs) - 1, np.asarray(s["points"], np.float32), int(s["label"] == "hotspot"), iid))
    return imgs, items


class Modules(Dataset):
    def __init__(self, imgs, items, idx, train, seed=0, res_aug=0.0):
        self.imgs, self.items, self.idx, self.train = imgs, items, list(idx), train
        self.rng = np.random.RandomState(seed)
        self.res_aug = res_aug

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        im, quad, y, _ = self.items[self.idx[j]]
        r = self.rng
        if self.train:
            side = math.sqrt(max(cv2.contourArea(quad), 1.0))
            quad = quad + r.normal(0, 0.025 * side, quad.shape).astype(np.float32)
        x = stretch(module_crop(self.imgs[im], quad))
        if self.train:
            if r.rand() < 0.5: x = x[::-1]
            if r.rand() < 0.5:
                c = np.quantile(x, r.uniform(0.85, 0.99))
                x = np.clip(x / max(c, 1e-3), 0, 1)
            if r.rand() < 0.8: x = np.clip(x, 0, 1) ** r.uniform(0.7, 1.4)
            if r.rand() < 0.3: x = cv2.GaussianBlur(x, (3, 3), r.uniform(0.3, 0.9))
            if r.rand() < 0.5: x = np.clip(x + r.normal(0, r.uniform(0, 0.03), x.shape), 0, 1)
            if r.rand() < self.res_aug:
                f = r.uniform(0.35, 0.8)
                h, w = x.shape
                x = cv2.resize(cv2.resize(x, (max(int(w * f), 4), max(int(h * f), 4)), interpolation=cv2.INTER_AREA),
                               (w, h), interpolation=cv2.INTER_LINEAR)
            x = np.ascontiguousarray(x, np.float32)
        return to_input(np.ascontiguousarray(x, np.float32)), y


def worker_init(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.RandomState(info.seed % (2 ** 32))


def auc(score, pos):
    pos = np.asarray(pos, bool)
    order = np.argsort(score)
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def best_f1(score, pos):
    pos = np.asarray(pos, bool)
    order = np.argsort(-score)
    tp = np.cumsum(pos[order]); k = np.arange(1, len(score) + 1)
    f1 = 2 * tp / (k + pos.sum())
    i = int(f1.argmax())
    return float(f1[i]), float(score[order][i])


def make_model(args, device):
    if getattr(args, "timm_pretrained", None):
        kw = dict(dynamic_img_size=True, dynamic_img_pad=True) if "vit" in args.timm_pretrained else {}
        return timm.create_model(args.timm_pretrained, pretrained=True, num_classes=2, **kw).to(device)
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    model = timm.create_model(ck["backbone"], pretrained=False, num_classes=len(ck["classes"]))
    model.load_state_dict(ck["model"])
    model.reset_classifier(2)
    return model.to(device)


def predict(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _ in loader:
            out.append(torch.softmax(model(x.to(device)).float(), 1)[:, 1].cpu().numpy())
    model.train()
    return np.concatenate(out)


def train_fold(imgs, items, tr, args, device):
    model = make_model(args, device)
    ds = Modules(imgs, items, tr, train=True, seed=args.seed, res_aug=args.res_aug)
    y = np.array([items[i][2] for i in tr])
    w = np.where(y == 1, args.pos_frac / y.mean(), (1 - args.pos_frac) / (1 - y.mean()))
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), args.samples, replacement=True)
    loader = DataLoader(ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                        worker_init_fn=worker_init, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    model.train()
    for ep in range(args.epochs):
        tot = 0.0
        for x, t in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.to(device)).float(), t.to(device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += float(loss)
        print(f"    epoch {ep + 1}/{args.epochs} loss {tot / len(loader):.4f}", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds.json")
    ap.add_argument("--init", default="outputs/models/ism_cls.pt")
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--test-root", default="test_set/test")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--samples", type=int, default=24000, help="modules drawn per epoch")
    ap.add_argument("--pos-frac", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--timm-pretrained", default=None, help="start from this timm model's pretrained weights")
    ap.add_argument("--res-aug", type=float, default=0.0, help="probability of a down-and-up resize of the crop")
    ap.add_argument("--exclude-folds", default="", help="comma list of --folds values whose frames are left out of training and validation, e.g. 3 with outputs/folds_groups.json: the scene group whose frames carry no hotspot labels (11/11)")
    ap.add_argument("--out-models", default="outputs/models/hot_cls")
    ap.add_argument("--out-test", default="outputs/ir/hot_cls_test.json")
    ap.add_argument("--out-oof", default="outputs/ir/hot_cls_oof.json")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)

    imgs, items = load_training(args.train_root)
    folds = json.load(open(args.folds))
    if args.exclude_folds:
        drop = {int(x) for x in args.exclude_folds.split(",")}
        items = [it for it in items if int(folds[it[3]]) not in drop]
    fold_of = np.array([folds[it[3]] for it in items])
    y = np.array([it[2] for it in items])
    print(f"{len(imgs)} training IR frames, {len(items)} modules, {y.sum()} hotspot", flush=True)

    cache = json.load(open(args.cache))
    test_keys = sorted(k for k in cache if "/IR/" in k)
    test_items, test_imgs = [], []
    for k in test_keys:
        test_imgs.append(cv2.imread(os.path.join(args.test_root, k.split("/", 1)[1]), cv2.IMREAD_GRAYSCALE))
        test_items += [(len(test_imgs) - 1, np.asarray(q, np.float32), 0, k) for q in cache[k]["quads"]]
    test_loader = DataLoader(Modules(test_imgs, test_items, range(len(test_items)), train=False),
                             batch_size=512, num_workers=args.workers)

    oof = np.zeros(len(items), np.float32)
    test_p = np.zeros(len(test_items), np.float32)
    os.makedirs(args.out_models, exist_ok=True)
    for f in sorted(set(fold_of)):
        tr, va = np.where(fold_of != f)[0], np.where(fold_of == f)[0]
        print(f"fold {f}: train {len(tr)} ({y[tr].sum()} hot), held out {len(va)} ({y[va].sum()} hot)", flush=True)
        model = train_fold(imgs, items, tr, args, device)
        va_loader = DataLoader(Modules(imgs, items, va, train=False), batch_size=512, num_workers=args.workers)
        oof[va] = predict(model, va_loader, device)
        f1, th = best_f1(oof[va], y[va])
        print(f"  fold {f} held-out AUC {auc(oof[va], y[va]):.4f}  best F1 {f1:.3f} at p >= {th:.3f}", flush=True)
        test_p += predict(model, test_loader, device) / len(set(fold_of))
        torch.save({"model": model.state_dict(), "args": vars(args), "fold": int(f)},
                   os.path.join(args.out_models, f"fold{f}.pt"))
    f1, th = best_f1(oof, y)
    print(f"out-of-fold: AUC {auc(oof, y):.4f}  best F1 {f1:.3f} at p >= {th:.3f}", flush=True)
    json.dump({"items": [{"iid": it[3], "label": int(it[2]), "p": round(float(p), 5)} for it, p in zip(items, oof)],
               "auc": auc(oof, y), "best_f1": f1, "threshold": th}, open(args.out_oof, "w"))
    frames = {}
    for (im, q, _, k), p in zip(test_items, test_p):
        frames.setdefault(k, []).append({"points": q.tolist(), "p": round(float(p), 5)})
    json.dump({"frames": frames, "args": vars(args)}, open(args.out_test, "w"))
    print(f"test: {len(test_items)} modules scored -> {args.out_test}")


if __name__ == "__main__":
    main()
