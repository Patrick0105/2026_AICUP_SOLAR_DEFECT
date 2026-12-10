"""Module fault-type classifier trained on PVF-10, applied to the new site."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from hot_blob import _order_tall

W, H, UP = 60, 110, 2
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def class_name(folder):
    return re.sub(r"^\d+", "", folder).strip().lower()


def load_split(root, split):
    paths, names = [], []
    for d in sorted(os.listdir(os.path.join(root, split))):
        for f in sorted(glob.glob(os.path.join(root, split, d, "*"))):
            paths.append(f); names.append(class_name(d))
    return paths, names


def to_tensor(bgr):
    x = cv2.cvtColor(cv2.resize(bgr, (W * UP, H * UP), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    x = (x.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def module_crop_color(img, quad):
    dst = np.float32([[0, 0], [2 * W - 1, 0], [2 * W - 1, 2 * H - 1], [0, 2 * H - 1]])
    M = cv2.getPerspectiveTransform(_order_tall(quad), dst)
    r = cv2.warpPerspective(img, M, (2 * W, 2 * H), flags=cv2.INTER_LINEAR)
    return cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA)


class Crops(Dataset):
    def __init__(self, images, labels, train, seed=0):
        self.images, self.labels, self.train = images, labels, train
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = self.images[i]
        if self.train:
            r = self.rng
            if r.rand() < 0.5: x = x[:, ::-1]
            if r.rand() < 0.5: x = x[::-1]
            if r.rand() < 0.5:
                a = r.uniform(0.85, 1.15); b = r.uniform(-15, 15)
                x = np.clip(x.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
            if r.rand() < 0.3: x = cv2.GaussianBlur(np.ascontiguousarray(x), (3, 3), r.uniform(0.3, 0.9))
            x = np.ascontiguousarray(x)
        return to_tensor(x), self.labels[i]


def worker_init(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.RandomState(info.seed % (2 ** 32))


def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    x = np.concatenate([a, b]); rk = np.argsort(np.argsort(x)) + 1
    return float((rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="external/PVF-10/PVF-10/PVF_10_110x60")
    ap.add_argument("--backbone", default="convnext_tiny.fb_in22k_ft_in1k")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--test-root", default="test_set/test")
    ap.add_argument("--out-model", default="outputs/models/pvf10_cls.pt")
    ap.add_argument("--out-probs", default="outputs/ir/pvf10_probs_new.json")
    ap.add_argument("--up", type=int, default=2, help="input scale over the 60x110 crops")
    ap.add_argument("--tta", action="store_true", help="average plain and mirrored crops for the new-site modules")
    ap.add_argument("--skip-groups", action="store_true")
    args = ap.parse_args()
    global UP
    UP = args.up
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tr_p, tr_n = load_split(args.root, "train")
    te_p, te_n = load_split(args.root, "test")
    classes = sorted(set(tr_n))
    ytr = np.array([classes.index(n) for n in tr_n]); yte = np.array([classes.index(n) for n in te_n])
    Xtr = [cv2.imread(p) for p in tr_p]; Xte = [cv2.imread(p) for p in te_p]
    print(f"PVF-10: {len(Xtr)} train, {len(Xte)} test, classes {classes}", flush=True)

    model = timm.create_model(args.backbone, pretrained=True, num_classes=len(classes)).to(args.device)
    w = 1.0 / np.bincount(ytr)[ytr]
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(ytr), replacement=True)
    loader = DataLoader(Crops(Xtr, ytr, True, args.seed), batch_size=args.batch, sampler=sampler, num_workers=4,
                        worker_init_fn=worker_init, drop_last=True)
    te_loader = DataLoader(Crops(Xte, yte, False), batch_size=256, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(loader), pct_start=0.1)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)

    def predict(dl):
        model.eval(); out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, _ in dl:
                out.append(torch.softmax(model(x.to(args.device)).float(), 1).cpu().numpy())
        model.train()
        return np.concatenate(out)

    for ep in range(args.epochs):
        tot = 0.0
        for x, t in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.to(args.device)).float(), t.to(args.device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            acc = float((predict(te_loader).argmax(1) == yte).mean())
            print(f"epoch {ep + 1}/{args.epochs} loss {tot / len(loader):.4f} PVF-10 test accuracy {acc:.4f}", flush=True)
    P = predict(te_loader)
    print(f"best PVF-10 test accuracy {(P.argmax(1) == yte).mean():.4f}", flush=True)
    os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
    torch.save({"model": model.state_dict(), "backbone": args.backbone, "classes": classes, "args": vars(args)},
               args.out_model)

    site = json.load(open(args.sites)); cache = json.load(open(args.cache))
    frames = {}
    model.eval()
    for k in sorted(k for k in cache if "/IR/" in k and site.get(os.path.basename(k)) == "new"):
        img = cv2.imread(os.path.join(args.test_root, k.split("/", 1)[1]), cv2.IMREAD_COLOR)
        crops = [module_crop_color(img, q) for q in cache[k]["quads"]]
        p = 0
        for fl in ((None, 0, 1, -1) if args.tta else (None,)):
            xs = torch.stack([to_tensor(c if fl is None else np.ascontiguousarray(cv2.flip(c, fl))) for c in crops])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                p = p + torch.softmax(model(xs.to(args.device)).float(), 1).cpu().numpy()
        p = p / (4 if args.tta else 1)
        frames[k] = [{"points": q, "p": [round(float(v), 4) for v in row]} for q, row in zip(cache[k]["quads"], p)]
    json.dump({"classes": classes, "frames": frames}, open(args.out_probs, "w"))
    if args.skip_groups:
        return

    d16 = json.load(open("outputs/ir/dots_new.json")); d17 = json.load(open("outputs/ir/dots_new_1017c.json"))
    flags = [f for f in json.load(open("outputs/ir/flags_1017c.json")) if f["site"] == "new"]
    groups = {
        "junction box [~5%]": [(r["key"], r["i"]) for r in d16 if r["tier"] is not None and r["tier"] >= 3
                               and 0.3 <= r["cx"] < 0.7 and r["cy"] >= 0.8],
        "top-edge dots [~0%]": [(r["key"], r["i"]) for r in d17 if r["cy"] < 0.2 and r["cx"] < 0.7],
        "left-edge dots": [(r["key"], r["i"]) for r in d17 if r["cx"] < 0.2 and r["tier"] is None],
        "crowded right 15-20 [~44%]": [(r["key"], r["i"]) for r in d17 if r["tier"] == 8 and r["cx"] >= 0.7],
        "top-right dot [~48%]": [(f["key"], f["i"]) for f in flags if f["prio"] and f["prio"][0] == 3],
        "blob >= 101 [~48%]": [(f["key"], f["i"]) for f in flags if f["prio"] and f["prio"][0] == 1],
        "every current flag [~50%]": [(f["key"], f["i"]) for f in flags],
    }
    prob = {(k, i): np.array(o["p"]) for k, v in frames.items() for i, o in enumerate(v)}
    for g, ks in groups.items():
        Pg = np.stack([prob[x] for x in ks if x in prob])
        top = np.argsort(-Pg.mean(0))[:3]
        print(f"  {g:28s} n {len(Pg):5d}  " + ", ".join(f"{classes[c]} {Pg.mean(0)[c]:.2f}" for c in top), flush=True)
    good = groups["crowded right 15-20 [~44%]"] + groups["top-right dot [~48%]"] + groups["blob >= 101 [~48%]"]
    junk = groups["junction box [~5%]"] + groups["top-edge dots [~0%]"]
    for name, score in (("hot cell", lambda p: p[classes.index("hot cell")]),
                        ("1 - healthy", lambda p: 1 - p[classes.index("healthy panel")]),
                        ("hot cell - junction box", lambda p: p[classes.index("hot cell")] - p[classes.index("junction box heat")])):
        print(f"best AUC good-vs-junk with {name}: {auc([score(prob[x]) for x in good if x in prob], [score(prob[x]) for x in junk if x in prob]):.3f}",
              flush=True)


if __name__ == "__main__":
    main()
