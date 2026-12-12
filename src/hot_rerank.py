"""Module hotspot reranker: fine-tuned two-crop classifier with gain-normalised input."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

SIZE = (140, 224)
WORK = "outputs/hot_rerank"
MEAN = np.float32([0.485, 0.456, 0.406]); STD = np.float32([0.229, 0.224, 0.225])
LUT = None


def warp(gray, quad, scale):
    from hot_blob import _order_tall
    src = _order_tall(quad); c = src.mean(0)
    src = np.float32(c + (src - c) * scale)
    W, H = SIZE
    M = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
    return cv2.warpPerspective(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def inner(crop):
    W, H = SIZE; mx, my = int(W * 0.13), int(H * 0.13)
    return crop[my:H - my, mx:W - mx]


def frame_crops(gray, quads, ctx=3.0):
    mods = [warp(gray, q, 1.36) for q in quads]; ctxs = [warp(gray, q, ctx) for q in quads]
    mmed = np.float32([np.median(inner(m)) for m in mods])
    pix = np.concatenate([inner(m).ravel() for m in mods])
    fmed = float(np.median(pix)); spread = max(float(np.percentile(pix, 90) - np.percentile(pix, 10)) / 2.56, 4.0)
    meta = np.float32([[fmed, spread, m] for m in mmed])
    return np.stack([np.stack([a, b]) for a, b in zip(mods, ctxs)]), meta


def palette_grey(img, pal):
    from scipy.spatial import cKDTree
    if "tree" not in pal:
        pal["tree"] = cKDTree(np.float32(pal["bgr"])); pal["tv"] = np.float32(pal["t"])
    flat = img.reshape(-1, 3)
    col, inv = np.unique(flat, axis=0, return_inverse=True)
    _, j = pal["tree"].query(col.astype(np.float32))
    return np.clip(np.round(255 * pal["tv"][j]), 0, 255).astype(np.uint8)[inv.ravel()].reshape(img.shape[:2])


def new_site_grey(path, alpha, pal=None):
    if pal is not None:
        return palette_grey(cv2.imread(path), pal)
    if alpha < 0:
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.imread(path)
    m = img.min(2).astype(np.float32)
    if np.isinf(alpha):
        return m.astype(np.uint8)
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.clip(np.round((lum + alpha * m) / (1 + alpha)), 0, 255).astype(np.uint8)


def extract(a):
    from yolo_style_train import style
    os.makedirs(a.work, exist_ok=True)
    groups = json.load(open(a.folds))
    X, M, Y, G, F, V = [], [], [], [], [], []
    files = [] if a.test_only else sorted(glob.glob(os.path.join(a.root, "IR", "label", "*.json")))
    for n, f in enumerate(files):
        iid = os.path.basename(f)[:-5]
        if groups.get(iid) not in (0, 1, 2):
            continue
        S = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if s["label"] in ("solar_panel", "hotspot")
             and len(s["points"]) >= 3]
        if not S:
            continue
        img = cv2.imread(os.path.join(a.root, "IR", "image", iid + ".jpg"))
        segs = [s["points"] for s in S]
        for v in range(a.styles + 1):
            if v == 0:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                np.random.seed((zlib.crc32(iid.encode()) + 7919 * v) % 2 ** 32)
                gray = cv2.cvtColor(style(img, segs), cv2.COLOR_BGR2GRAY)
            x, m = frame_crops(gray, segs, a.ctx_scale)
            X.append(x); M.append(m); Y += [int(s["label"] == "hotspot") for s in S]
            G += [groups[iid]] * len(S); F += [iid] * len(S); V += [v] * len(S)
        if n % 100 == 0:
            print(f"  train {n}/{len(files)}", flush=True)
    if not a.test_only:
        np.savez(os.path.join(a.work, f"crops_train{a.crops}.npz"), x=np.concatenate(X), meta=np.concatenate(M), y=np.int8(Y),
                 group=np.int8(G), frame=np.array(F), variant=np.int8(V))
        print(f"training crops {sum(len(x) for x in X)} ({sum(Y)} hotspot) from groups 0-2, {a.styles} style draws", flush=True)
    mods = json.load(open(a.modules))["frames"]; site = json.load(open(a.sites))
    keys = sorted(k for k in mods if "/IR/" in k and site[k.split("/")[-1]] == "new")
    pal = json.load(open(a.palette)) if a.palette else None
    X, M, R = [], [], []
    for k in keys:
        gray = new_site_grey(os.path.join(a.test_root, k), a.grey, pal)
        x, m = frame_crops(gray, [o["points"] for o in mods[k]], a.ctx_scale)
        if a.rgb:
            img = np.ascontiguousarray(cv2.imread(os.path.join(a.test_root, k))[:, :, ::-1])
            x = np.stack([np.stack([warp(img, q["points"], 1.36), warp(img, q["points"], a.ctx_scale)]) for q in mods[k]])
        X.append(x); M.append(m); R += [[k, i] for i in range(len(mods[k]))]
    np.savez(os.path.join(a.work, f"crops_test{a.crops}.npz"), x=np.concatenate(X), meta=np.concatenate(M), ref=np.array(R, dtype=object))
    print(f"new-site crops {len(R)}", flush=True)


def channels(x, meta, rng=None):
    if x.ndim == 5:
        c = x.astype(np.float32).transpose(0, 1, 4, 2, 3) / 255.0
        return (c - MEAN[None, None, :, None, None]) / STD[None, None, :, None, None]
    g = x.astype(np.float32)
    fm, sp, mm = (meta[:, i][:, None, None, None] for i in range(3))
    if rng is not None:
        gain = rng.uniform(0.85, 1.15, (len(x), 1, 1, 1)).astype(np.float32)
        off = rng.uniform(-12, 12, (len(x), 1, 1, 1)).astype(np.float32)
        g = np.clip(g * gain + off, 0, 255); fm = fm * gain + off; mm = mm * gain + off; sp = sp * gain
    if LUT is not None:
        if rng is not None:
            g = 255.0 * (np.clip(g, 0, 255) / 255.0) ** rng.uniform(0.8, 1.25, (len(x), 1, 1, 1)).astype(np.float32)
        c = LUT[np.clip(np.rint(g), 0, 255).astype(np.int32)].transpose(0, 1, 4, 2, 3) / 255.0
        return (c - MEAN[None, None, :, None, None]) / STD[None, None, :, None, None]
    c1 = np.clip(128 + 32 * (g - fm) / sp, 0, 255); c2 = np.clip(128 + 32 * (g - mm) / sp, 0, 255)
    c = np.stack([g, c1, c2], 2) / 255.0
    return (c - MEAN[None, None, :, None, None]) / STD[None, None, :, None, None]


def build(model_path, device, dom_ln=False):
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel

    class GRL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lam):
            ctx.lam = lam; return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -ctx.lam * g, None

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.siglip = getattr(AutoConfig.from_pretrained(model_path), "vision_config", None) is not None
            if self.siglip:
                from transformers import SiglipVisionModel
                self.bb = SiglipVisionModel.from_pretrained(model_path)
            else:
                self.bb = AutoModel.from_pretrained(model_path)
            cfg = self.bb.config
            d = getattr(cfg, "hidden_size", None) or cfg.hidden_sizes[-1]
            self.head = nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
            self.dom = nn.Sequential(*([nn.LayerNorm(4 * d)] if dom_ln else []), nn.Linear(4 * d, 256), nn.GELU(), nn.Linear(256, 1))

        def embed(self, x):
            B = x.shape[0]
            if self.siglip:
                m = torch.as_tensor(MEAN, device=x.device).view(1, 1, 3, 1, 1)
                s = torch.as_tensor(STD, device=x.device).view(1, 1, 3, 1, 1)
                o = self.bb(pixel_values=((x * s + m) - 0.5).flatten(0, 1) / 0.5, interpolate_pos_encoding=True)
                return torch.cat([o.pooler_output, o.last_hidden_state.mean(1)], 1).view(B, -1)
            h = self.bb(pixel_values=x.flatten(0, 1)).last_hidden_state
            if h.dim() == 4:
                e = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
            else:
                e = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
            return e.view(B, -1)

        def forward(self, x, lam=0.0, domain=False):
            e = self.embed(x)
            out = self.head(e).squeeze(1)
            return (out, self.dom(GRL.apply(e, lam)).squeeze(1)) if domain else out

    return Net().to(device)


def roc_auc(y, s):
    y = np.asarray(y) > 0; s = np.asarray(s, np.float64)
    order = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s[np.r_[False, np.diff(s[order]) == 0]] if len(s) > 1 else []):
        r[s == v] = r[s == v].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def score(net, X, Mt, device, bs=128, tta=2):
    import torch
    net.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(X), bs):
            x = torch.from_numpy(channels(X[s:s + bs], Mt[s:s + bs])).to(device)
            p = net(x).float()
            p = p + net(torch.flip(x, dims=[-1])).float()
            if tta == 4:
                p = p + net(torch.flip(x, dims=[-2])).float() + net(torch.flip(x, dims=[-2, -1])).float()
            out.append((p / tta).cpu().numpy())
    net.train()
    return np.concatenate(out)


def weights_path(a, suffix):
    return os.path.join(a.save_dir, f"{a.tag}_h{a.hold}{suffix}.pt")


def save_weights(net, a, suffix):
    import torch
    os.makedirs(a.save_dir, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, weights_path(a, suffix))
    print(f"weights -> {weights_path(a, suffix)}", flush=True)


def how(a):
    return (f"src/hot_rerank.py train hold {a.hold} model {a.model} epochs {a.epochs} steps {a.steps} bs {a.bs} "
            f"lr {a.lr} dann {a.dann} dom_ln {a.dom_ln} seed {a.seed}"
            + (f" newneg {a.newneg} x{a.newneg_k}" if a.newneg else "") + (f" crops {a.crops}" if a.crops else "")
            + (f" rgb-lut {a.rgb_lut} test-crops {a.test_crops}" if a.rgb_lut else ""))


def score_saved(a):
    """Score files of a trained member from its saved weights (the files train writes, without retraining)."""
    import torch
    global LUT
    if a.rgb_lut:
        LUT = np.float32(json.load(open(a.rgb_lut))["rgb"])
    T = np.load(os.path.join(a.work, f"crops_test{a.test_crops or a.crops}.npz"), allow_pickle=True)
    XT, MT = T["x"], T["meta"]
    net = build(a.model, a.device, a.dom_ln)

    def scores_of(suffix, tta):
        net.load_state_dict(torch.load(weights_path(a, suffix), map_location=a.device))
        return score(net, XT, MT, a.device, tta=tta)

    files = [("", scores_of("", 2), "")]
    if a.variants:
        snaps = [scores_of(f"_ep{e}", 4) for e in (a.epochs - 2, a.epochs - 1)] + [scores_of("", 4)]
        files += [("v", snaps[-1], " | four-way flip TTA"), ("s", np.mean(snaps, 0), " | four-way flip TTA, mean of the last three epochs")]
    os.makedirs(a.out_dir, exist_ok=True)
    for suf, sv, note in files:
        o = {"_how": how(a) + note + " | scored from saved weights", "hold": a.hold,
             "test": [[k, int(i), float(x)] for (k, i), x in zip(T["ref"], sv)]}
        json.dump(o, open(os.path.join(a.out_dir, f"scores_{a.tag}{suf}_h{a.hold}.json"), "w"))
        print(f"-> {a.out_dir}/scores_{a.tag}{suf}_h{a.hold}.json", flush=True)


def train(a):
    import torch
    import torch.nn.functional as Fn
    global LUT
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    if a.rgb_lut:
        LUT = np.float32(json.load(open(a.rgb_lut))["rgb"])
    D = np.load(os.path.join(a.work, f"crops_train{a.crops}.npz"))
    T = np.load(os.path.join(a.work, f"crops_test{a.test_crops or a.crops}.npz"), allow_pickle=True)
    X, Mt, y, g, v = D["x"], D["meta"], D["y"].astype(np.float32), D["group"], D["variant"]
    tr = np.where(g != a.hold)[0] if a.hold >= 0 else np.arange(len(y))
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    XT, MT = T["x"], T["meta"]
    print(f"hold {a.hold}: train crops {len(tr)} ({len(pos)} hotspot); new-site crops {len(XT)}; model {a.model}", flush=True)
    nidx = np.zeros(0, int)
    if a.newneg:
        ref = {(k, int(i)): j for j, (k, i) in enumerate(T["ref"])}
        nidx = np.array([ref[(k, int(i))] for k, i in json.load(open(a.newneg))["neg"] if (k, int(i)) in ref])
        print(f"new-site negatives: {len(nidx)} from {a.newneg}, {a.newneg_k} added to each batch", flush=True)
    net = build(a.model, a.device, a.dom_ln)
    bbp = [p for n, p in net.named_parameters() if n.startswith("bb.")]
    hp = [p for n, p in net.named_parameters() if not n.startswith("bb.")]
    opt = torch.optim.AdamW([{"params": bbp, "lr": a.lr}, {"params": hp, "lr": a.lr * 30}], weight_decay=0.05)
    n_pos = min(len(pos), a.steps * a.bs // 4)
    steps_total = a.epochs * a.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 30], total_steps=steps_total, pct_start=0.1)
    t0 = time.time(); step = 0; snaps = []
    for ep in range(a.epochs):
        idx = np.concatenate([rng.choice(pos, a.steps * a.bs // 4, replace=len(pos) < a.steps * a.bs // 4),
                              rng.choice(neg, a.steps * a.bs - a.steps * a.bs // 4, replace=False)])
        rng.shuffle(idx); tot = dl = 0.0
        for s in range(a.steps):
            b = np.sort(idx[s * a.bs:(s + 1) * a.bs])
            xb = channels(X[b], Mt[b], rng); yn = y[b]
            if len(nidx):
                t = np.sort(rng.choice(nidx, a.newneg_k, replace=False))
                xb = np.concatenate([xb, channels(XT[t], MT[t], rng)]); yn = np.concatenate([yn, np.zeros(len(t), np.float32)])
            if rng.random() < 0.5:
                xb = xb[..., ::-1]
            if rng.random() < 0.5:
                xb = xb[..., ::-1, :]
            xb = torch.from_numpy(np.ascontiguousarray(xb)).to(a.device); yb = torch.from_numpy(yn).to(a.device)
            lam = a.dann * min(1.0, step / (0.3 * steps_total))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, ds = net(xb, lam, domain=True)
                loss = Fn.binary_cross_entropy_with_logits(out.float(), yb)
                if a.dann > 0:
                    t = np.sort(rng.choice(len(XT), a.bs, replace=False))
                    xt = torch.from_numpy(channels(XT[t], MT[t], rng)).to(a.device)
                    _, dt = net(xt, lam, domain=True)
                    dloss = (Fn.binary_cross_entropy_with_logits(ds.float(), torch.zeros_like(ds.float())) +
                             Fn.binary_cross_entropy_with_logits(dt.float(), torch.ones_like(dt.float()))) / 2
                    loss = loss + dloss; dl += float(dloss)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); step += 1
            tot += float(loss)
        msg = f"epoch {ep + 1}/{a.epochs} loss {tot / a.steps:.4f} domain {dl / a.steps:.4f} {time.time() - t0:.0f}s"
        if a.hold >= 0:
            h = np.where((g == a.hold) & (v == 0))[0]
            sh = score(net, X[h], Mt[h], a.device)
            msg += f" | held-out group {a.hold} AUC {roc_auc(y[h], sh):.3f} ({int(y[h].sum())} hot / {len(h)})"
        print(msg, flush=True)
        if a.variants and ep >= a.epochs - 3:
            snaps.append(score(net, XT, MT, a.device, tta=4))
            if a.save_dir and ep < a.epochs - 1:
                save_weights(net, a, f"_ep{ep + 1}")
    if a.save_dir:
        save_weights(net, a, "")
    out = {"_how": how(a), "hold": a.hold}
    if a.hold >= 0:
        h = np.where((g == a.hold) & (v == 0))[0]
        out["heldout_auc"] = roc_auc(y[h], score(net, X[h], Mt[h], a.device))
    s = score(net, XT, MT, a.device)
    out["test"] = [[k, int(i), float(x)] for (k, i), x in zip(T["ref"], s)]
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, f"scores_{a.tag}_h{a.hold}.json"), "w"))
    print(f"-> {a.out_dir}/scores_{a.tag}_h{a.hold}.json", flush=True)
    for sfx in [x for x in a.rescore.split(",") if x]:
        if not os.path.exists(os.path.join(a.work, f"crops_test{sfx}.npz")):
            print(f"crops_test{sfx}.npz missing: not rescored", flush=True); continue
        T2 = np.load(os.path.join(a.work, f"crops_test{sfx}.npz"), allow_pickle=True)
        assert (T2["ref"] == T["ref"]).all(), sfx
        o = dict(out, _how=out["_how"] + f" | rescored on crops_test{sfx}.npz"); o.pop("heldout_auc", None)
        o["test"] = [[k, int(i), float(x)] for (k, i), x in zip(T["ref"], score(net, T2["x"], T2["meta"], a.device))]
        json.dump(o, open(os.path.join(a.out_dir, f"scores_{a.tag}{sfx.lstrip('_')}_h{a.hold}.json"), "w"))
        print(f"-> {a.out_dir}/scores_{a.tag}{sfx.lstrip('_')}_h{a.hold}.json", flush=True)
    if a.variants:
        for suf, sv in (("v", snaps[-1]), ("s", np.mean(snaps, 0))):
            o = dict(out, _how=out["_how"] + (" | four-way flip TTA" if suf == "v" else
                                              " | four-way flip TTA, mean of the last three epochs"))
            o.pop("heldout_auc", None)
            o["test"] = [[k, int(i), float(x)] for (k, i), x in zip(T["ref"], sv)]
            json.dump(o, open(os.path.join(a.out_dir, f"scores_{a.tag}{suf}_h{a.hold}.json"), "w"))
            print(f"-> {a.out_dir}/scores_{a.tag}{suf}_h{a.hold}.json", flush=True)


def evaluate(a):
    from scipy.stats import spearmanr
    from shapely.geometry import Polygon
    from sklearn.metrics import roc_auc_score
    from hot_ctx_probe import measured_groups
    S = json.load(open(os.path.join(a.out_dir, f"scores_{a.tag}_h{a.hold}.json")))
    sc = {(k, i): x for k, i, x in S["test"]}
    G = measured_groups()
    sub = json.load(open(a.submission)); mods = json.load(open(a.modules))["frames"]
    marks = set()
    for k in {k for k, _ in sc}:
        mp = [Polygon(m["points"]) for m in mods[k]]
        for o in sub.get(k, []):
            if o["label"] == "hotspot":
                p = Polygon(o["points"]); io = [p.intersection(m).area / p.union(m).area for m in mp]
                if max(io) > 0.5:
                    marks.add((k, int(np.argmax(io))))
    member = {}
    for name, mem, rate in G:
        for m in mem:
            member.setdefault(tuple(m), []).append((name, rate))
    rates, means, ns = [], [], []
    for name, mem, rate in G:
        x = [sc[tuple(m)] for m in mem if tuple(m) in sc]
        rates.append(rate); means.append(float(np.mean(x))); ns.append(len(x))
    rho, p = spearmanr(rates, means)
    lo = [sc[tuple(m)] for name, mem, rate in G if rate <= 0.31 for m in mem if tuple(m) in sc]
    hi = [sc[tuple(m)] for name, mem, rate in G if rate >= 0.51 for m in mem if tuple(m) in sc]
    auc = roc_auc_score([0] * len(lo) + [1] * len(hi), lo + hi)
    print(f"{S['_how']}" + (f"; held-out AUC {S['heldout_auc']:.3f}" if "heldout_auc" in S else ""))
    print(f"measured groups: Spearman(group mean, measured rate) rho {rho:+.2f} (p {p:.3f}); marks in low (<=0.31) vs high (>=0.51) groups AUC {auc:.3f}")
    for (name, _, rate), m, n in sorted(zip(G, means, ns), key=lambda t: t[0][2]):
        print(f"    {name:12s} rate {rate:4.2f}  n {n:4d}  mean score {m:+.2f}")
    mk = sorted(marks, key=lambda t: sc[t]); un = sorted((t for t in sc if t not in marks), key=lambda t: -sc[t])
    for name, L in (("lowest-scoring marks", mk), ("highest-scoring unmarked modules", un)):
        for n in (75, 150):
            known = [member[t] for t in L[:n] if t in member]
            kr = [np.mean([r for _, r in v]) for v in known]
            zero = sum(1 for v in known if max(r for _, r in v) <= 0.05)
            print(f"  {name} {n}: {len(known)} in measured groups (mean measured rate {np.mean(kr) if kr else float('nan'):.2f},"
                  f" {zero} in 0-5% groups), {n - len(known)} never measured")
    json.dump({"_how": S["_how"], "low_marks": [list(t) for t in mk[:300]], "top_unmarked": [list(t) for t in un[:300]]},
              open(os.path.join(a.out_dir, f"lists_{a.tag}_h{a.hold}.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "train", "score", "eval"])
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds_groups.json")
    ap.add_argument("--modules", default="outputs/ir/hot_cls_test.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--styles", type=int, default=2)
    ap.add_argument("--ctx-scale", type=float, default=3.0, help="extract: the neighbourhood crop's scale (x the module)")
    ap.add_argument("--crops", default="", help="suffix of the crop files: crops_train<suffix>.npz, crops_test<suffix>.npz")
    ap.add_argument("--grey", type=float, default=-1.0, help="extract: new-site grey; < 0 luminance, else (lum + a min(BGR)) / (1 + a), inf")
    ap.add_argument("--test-only", type=int, default=0, help="extract: only the new-site crops")
    ap.add_argument("--rgb", type=int, default=0, help="extract: new-site crops in colour (N, 2, H, W, 3), RGB")
    ap.add_argument("--rgb-lut", default="", help="train: grey training crops -> palette colours (outputs/ir/newsite_lut.json)")
    ap.add_argument("--test-crops", default="", help="train: suffix of the new-site crop file if not --crops")
    ap.add_argument("--palette", default="", help="extract: new-site grey = palette index along this curve (outputs/ir/newsite_palette.json)")
    ap.add_argument("--newneg", default="", help="train: JSON {'neg': [[frame, index], ...]} of new-site modules measured at ~0 %%")
    ap.add_argument("--newneg-k", type=int, default=4, help="train: new-site negatives added to each batch")
    ap.add_argument("--rescore", default="", help="train: comma-separated crops_test suffixes also scored by the trained network")
    ap.add_argument("--model", default=os.path.expanduser(
        "~/.cache/huggingface/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--hold", type=int, default=-1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--dann", type=float, default=0.3)
    ap.add_argument("--dom-ln", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="b")
    ap.add_argument("--out-dir", default="outputs/ir/hot_rerank")
    ap.add_argument("--submission", default="outputs/BEST_submission.json")
    ap.add_argument("--variants", type=int, default=0, help="1: also write <tag>v (four-way flip TTA) and <tag>s "
                    "(its mean over the last three epochs) score files; the <tag> file stays the two-way last epoch")
    ap.add_argument("--save-dir", default="", help="train: save the trained weights here (<tag>_h<hold>.pt, with "
                    "--variants also _ep<n>.pt of the two epochs before); score: read them from here")
    a = ap.parse_args()
    {"extract": extract, "train": train, "score": score_saved, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
