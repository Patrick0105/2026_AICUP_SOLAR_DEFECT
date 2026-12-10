"""Learned outline refinement network (evaluated during development; not used by the final configuration)."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

CW, CH = 80, 128
RECT = np.float32([[16, 24], [63, 24], [63, 103], [16, 103]])
SCALE = 8.0


def order_tall(q):
    q = np.float32(q)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    q = np.roll(q, -int(np.argmin(q.sum(1))), axis=0)
    if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[3] - q[0]):
        q = np.roll(q, -1, axis=0)
    return q


def align(q, ref):
    q, ref = np.float32(q), np.float32(ref)
    best = None
    for qq in (q, q[::-1]):
        for s in range(4):
            c = np.roll(qq, s, axis=0)
            d = float(np.square(c - ref).sum())
            if best is None or d < best[0]:
                best = (d, c)
    return best[1]


def warp(gray, q):
    M = cv2.getPerspectiveTransform(np.float32(q), RECT)
    return cv2.warpPerspective(gray, M, (CW, CH), flags=cv2.INTER_LINEAR, borderValue=0), M


def to_tensor_batch(crops):
    import torch
    x = torch.from_numpy(np.stack(crops).astype(np.float32) / 255.0)[:, None]
    return (x - 0.45) / 0.25


def build_model(hires=False):
    import torch.nn as nn
    import torchvision
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    if hires:
        m.maxpool = nn.Identity()
    w = m.conv1.weight.data.sum(1, keepdim=True)
    m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    m.conv1.weight.data = w
    m.fc = nn.Linear(512, 8)
    nn.init.zeros_(m.fc.weight); nn.init.zeros_(m.fc.bias)
    return m


def load_polys(root, mod, held, folds):
    imgs, polys = [], []
    for f in sorted(glob.glob(os.path.join(root, mod, "label", "*.json"))):
        iid = os.path.basename(f)[:-5]
        if held is not None and folds.get(iid) == held:
            continue
        g = cv2.imread(os.path.join(root, mod, "image", f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        ps = [np.float32(s["points"]) for s in json.load(open(f, encoding="utf-8"))["shapes"]
              if s["label"] in ("solar_panel", "hotspot", "crack") and len(s["points"]) == 4]
        if ps:
            imgs.append(g)
            polys += [(len(imgs) - 1, p) for p in ps]
    return imgs, polys


class Samples:
    def __init__(self, imgs, polys, seed=0, noise=1.0):
        self.imgs, self.polys, self.rng, self.noise = imgs, polys, np.random.default_rng(seed), noise

    def __len__(self):
        return 10 ** 7

    def __getitem__(self, _):
        rng = self.rng
        while True:
            k, g = self.polys[int(rng.integers(len(self.polys)))]
            side = float(min(cv2.minAreaRect(g)[1]))
            if side >= 4:
                break
        c, z = g.mean(0), self.noise
        q = c + (g - c) * rng.uniform(1 - 0.03 * z, 1 + 0.03 * z, size=2) + rng.normal(0, 0.02 * z * side, size=2)
        q = (q + rng.normal(0, 0.025 * z * side, size=(4, 2))).astype(np.float32)
        qo = order_tall(q)
        crop, M = warp(self.imgs[k], qo)
        t = cv2.perspectiveTransform(align(g, qo)[None], M)[0]
        if rng.random() < 0.5:
            crop = crop[:, ::-1]; t = t[[1, 0, 3, 2]].copy(); t[:, 0] = (CW - 1) - t[:, 0]
        if rng.random() < 0.5:
            crop = crop[::-1]; t = t[[3, 2, 1, 0]].copy(); t[:, 1] = (CH - 1) - t[:, 1]
        crop = crop.astype(np.float32)
        crop = np.clip(crop * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20), 0, 255)
        crop = 255.0 * (crop / 255.0) ** rng.uniform(0.7, 1.4)
        crop = np.clip(crop + rng.normal(0, rng.uniform(0, 4), crop.shape), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(crop), ((t - RECT) / SCALE).reshape(-1).astype(np.float32)


def collate(b):
    import torch
    return to_tensor_batch([x for x, _ in b]), torch.from_numpy(np.stack([y for _, y in b]))


def worker_init(i):
    import torch
    ds = torch.utils.data.get_worker_info().dataset
    ds.rng = np.random.default_rng(1000 + i + int(time.time()))


def train(args):
    import torch
    folds = json.load(open(args.folds))
    imgs, polys = load_polys(args.root, args.mod, args.held, folds)
    print(f"{args.mod}: {len(imgs)} frames, {len(polys)} outlines (held-out fold {args.held} left out)", flush=True)
    dev = torch.device("cuda")
    model = build_model(args.hires).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(Samples(imgs, polys, noise=args.noise), batch_size=args.batch, num_workers=args.workers,
                                     collate_fn=collate, worker_init_fn=worker_init, prefetch_factor=4)
    t0, step, run = time.time(), 0, None
    total = args.minutes * 60
    for x, y in dl:
        el = time.time() - t0
        if el > total:
            break
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * min(el / total, 1.0)))
        for gr in opt.param_groups:
            gr["lr"] = lr
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x)
        loss = torch.nn.functional.smooth_l1_loss(p.float(), y, beta=0.1)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        step += 1
        if step % 500 == 0:
            mae = (p.float() - y).abs().mean().item() * SCALE
            print(f"step {step} {el / 60:.1f} min loss {run:.4f} corner MAE {mae:.2f} px (window) lr {lr:.2e}", flush=True)
    torch.save({"state": model.state_dict(), "mod": args.mod, "held": args.held, "hires": args.hires,
                "noise": args.noise}, args.out)
    print(f"saved {args.out} after {step} steps", flush=True)
    os._exit(0)


class Refiner:
    def __init__(self, weights, device="cuda", passes=2):
        import torch
        self.torch, self.dev, self.passes = torch, torch.device(device), passes
        ck = torch.load(weights, map_location="cpu")
        self.model = build_model(ck.get("hires", False))
        self.model.load_state_dict(ck["state"])
        self.model.to(self.dev).eval()

    def __call__(self, gray, quads):
        torch = self.torch
        out = [None if q is None else np.float32(q) for q in quads]
        idx = [i for i, q in enumerate(out) if q is not None and min(cv2.minAreaRect(q)[1]) >= 4]
        for _ in range(self.passes):
            if not idx:
                break
            crops, Ms, qos = [], [], []
            for i in idx:
                qo = order_tall(out[i]); crop, M = warp(gray, qo)
                crops.append(crop); Ms.append(M); qos.append(qo)
            with torch.no_grad():
                p = []
                for s in range(0, len(crops), 512):
                    p.append(self.model(to_tensor_batch(crops[s:s + 512]).to(self.dev)).float().cpu().numpy())
                p = np.concatenate(p)
            for j, i in enumerate(idx):
                t = RECT + p[j].reshape(4, 2) * SCALE
                out[i] = cv2.perspectiveTransform(t[None].astype(np.float32), np.linalg.inv(Ms[j]))[0]
        return [None if q is None else [[round(float(x), 2), round(float(y), 2)] for x, y in q] for q in out]


class RefinerEnsemble:

    def __init__(self, weights, device="cuda", passes=2):
        self.parts = [Refiner(w, device, passes) for w in weights.split(",")]

    def __call__(self, gray, quads):
        outs = [r(gray, quads) for r in self.parts]
        res = []
        for i, q in enumerate(quads):
            ps = [o[i] for o in outs if o[i] is not None]
            if q is None or not ps:
                res.append(q if not ps else ps[0]); continue
            m = sum(align(p, ps[0]) for p in ps) / len(ps)
            res.append([[round(float(x), 2), round(float(y), 2)] for x, y in m])
        return res


def make_refiner(weights, device="cuda", passes=2):
    return RefinerEnsemble(weights, device, passes) if "," in weights else Refiner(weights, device, passes)


def rectify_like(q, ref):
    q, ref = np.float64(q), np.float64(ref)
    lx = ref[:, 0] <= ref[:, 0].mean(); ty = ref[:, 1] <= ref[:, 1].mean()
    x0, x1, y0, y1 = q[lx, 0].mean(), q[~lx, 0].mean(), q[ty, 1].mean(), q[~ty, 1].mean()
    return np.stack([np.where(lx, x0, x1), np.where(ty, y0, y1)], 1)


def apply(args):
    ref = make_refiner(args.weights, passes=args.passes)
    d = json.load(open(args.quads))
    out, n = {}, 0
    for k, v in d.items():
        if f"/{args.mod}/" not in k or not any(q is not None for q in v):
            out[k] = v; continue
        gray = cv2.imread(os.path.join(args.test_root, k), cv2.IMREAD_GRAYSCALE)
        rq, row = ref(gray, v), []
        for q, r in zip(v, rq):
            if q is None or r is None:
                row.append(q); continue
            b = (1 - args.alpha) * np.float64(q) + args.alpha * align(r, q)
            if args.rect:
                b = rectify_like(b, q)
            row.append([[round(float(x), 2), round(float(y), 2)] for x, y in b]); n += 1
        out[k] = row
    json.dump(out, open(args.out, "w"))
    print(f"refined {n} {args.mod} outlines (alpha {args.alpha}{', rectangles' if args.rect else ''}) -> {args.out}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "apply"))
    ap.add_argument("--mod", default="IR")
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds_groups.json")
    ap.add_argument("--held", type=int, default=None, help="fold left out for checking (None: train on all)")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--quads", default=None, help="apply: {frame key: [quad or null, ...]}")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--noise", type=float, default=1.0, help="perturbation scale of the training outlines (1: ~2.5%% "
                                                             "corner noise; 0.3 for fine corrections only)")
    ap.add_argument("--hires", action="store_true", help="stride-16 backbone (no max-pool)")
    ap.add_argument("--alpha", type=float, default=0.5, help="apply: blend weight of the refined corners (held-out "
                                                             "IR 10-26: 0.5 best of 0.25/0.5/1)")
    ap.add_argument("--rect", action="store_true", help="apply: keep image-aligned rectangles (new-site sources)")
    args = ap.parse_args()
    random.seed(0)
    train(args) if args.cmd == "train" else apply(args)


if __name__ == "__main__":
    main()
