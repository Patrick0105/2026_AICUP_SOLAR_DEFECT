"""Module hotspot classifier inputs with the 3x3 neighbourhood context."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

MOD = (140, 224)
CTX = (210, 336)
MEAN = np.float32([0.485, 0.456, 0.406]); STD = np.float32([0.229, 0.224, 0.225])


def tall(quad):
    from hot_blob import _order_tall
    return _order_tall(quad)


def warp(gray, quad, scale, size):
    src = tall(quad); c = src.mean(0)
    src = np.float32(c + (src - c) * scale)
    W, H = size
    M = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
    return cv2.warpPerspective(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def extract(args):
    import torch
    from transformers import AutoModel
    from yolo_style_train import style
    net = AutoModel.from_pretrained(args.model).eval().to(args.device)

    def feats(crops):
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for s in range(0, len(crops), 64):
                x = (np.repeat(np.stack(crops[s:s + 64])[..., None], 3, -1).astype(np.float32) / 255 - MEAN) / STD
                h = net(pixel_values=torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(args.device)).last_hidden_state
                out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy())
        return np.concatenate(out)

    groups = json.load(open(args.folds))
    tm, tc, ty, tg, tf = [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(args.root, "IR", "label", "*.json"))):
        iid = os.path.basename(f)[:-5]
        if groups.get(iid) not in (0, 1, 2):
            continue
        S = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if s["label"] in ("solar_panel", "hotspot")
             and len(s["points"]) >= 3]
        if not S:
            continue
        np.random.seed(zlib.crc32(iid.encode()))
        img = cv2.imread(os.path.join(args.root, "IR", "image", iid + ".jpg"))
        gray = cv2.cvtColor(style(img, [s["points"] for s in S]), cv2.COLOR_BGR2GRAY)
        for s in S:
            tm.append(warp(gray, s["points"], 1.36, MOD)); tc.append(warp(gray, s["points"], 3.0, CTX))
            ty.append(int(s["label"] == "hotspot")); tg.append(groups[iid]); tf.append(iid)
    print(f"training modules {len(ty)} ({sum(ty)} hotspot) from groups 0-2", flush=True)
    Fm, Fc = feats(tm), feats(tc)
    mods = json.load(open(args.modules))["frames"]; site = json.load(open(args.sites))
    keys = sorted(k for k in mods if "/IR/" in k and site[k.split("/")[-1]] == "new")
    xm, xc, ref = [], [], []
    for k in keys:
        gray = cv2.imread(os.path.join(args.test_root, k), cv2.IMREAD_GRAYSCALE)
        for i, m in enumerate(mods[k]):
            xm.append(warp(gray, m["points"], 1.36, MOD)); xc.append(warp(gray, m["points"], 3.0, CTX)); ref.append([k, i])
    print(f"new-site modules {len(ref)}", flush=True)
    Gm, Gc = feats(xm), feats(xc)
    os.makedirs(args.out_dir, exist_ok=True)
    name = next((x for x in args.model.split("/") if x.startswith("models--")), "models--" + os.path.basename(args.model)).split("--")[-1]
    out = os.path.join(args.out_dir, f"feats_{name}.npz")
    np.savez_compressed(out, train_mod=Fm, train_ctx=Fc, y=np.array(ty), group=np.array(tg), frame=np.array(tf),
                        test_mod=Gm, test_ctx=Gc, ref=np.array(ref, dtype=object))
    cv2.imwrite(os.path.join(args.out_dir, "ctx_example.png"), np.hstack([tc[int(np.argmax(ty))], xc[0]]))
    print(f"-> {out}", flush=True)


def measured_groups():
    J = lambda p, k: [(x[0], int(x[1])) for x in json.load(open(p))[k]]
    I = "outputs/ir/"
    G = [("cool A", J(I + "cooldots_1118.json", "tier_a"), 0.0), ("cool B", J(I + "cooldots_1118.json", "tier_b"), 0.0),
         ("direct_twin", J(I + "twins_direct_1117.json", "minority_twin"), 0.05),
         ("direct_bare", J(I + "twins_direct_1117.json", "minority_bare"), 0.30),
         ("hedged_min", J(I + "twins_minority_1115.json", "hedged"), 0.31), ("recal_add", J(I + "llp_hotspot_recal_1116.json", "add"), 0.35),
         ("unfl_high", J(I + "twins_views_1116.json", "unflagged_high"), 0.37), ("low_bare", J(I + "llp_hotspot_recal_1116.json", "low_bare"), 0.39),
         ("hedged_maj", J(I + "twins_minority_1115.json", "hedged_majority"), 0.51), ("bare_min", J(I + "twins_minority_1115.json", "bare"), 0.51),
         ("shell_twin", J(I + "twins_shell_1117.json", "minority_twin"), 0.54), ("shell_bare", J(I + "twins_shell_1117.json", "minority_bare"), 0.57),
         ("weak_bare", J(I + "twins_weakdots_1116.json", "weak_bare"), 0.58), ("saturated", J(I + "twins_saturated_1117.json", "saturated_bare"), 0.58),
         ("white27", J(I + "twins_white_1118.json", "low_twin"), 0.13), ("white98", J(I + "twins_white_1118.json", "low_bare"), 0.44),
         ("white_mid26", J(I + "llp_hotspot_white_1119.json", "drop"), 0.68), ("white_hi82", J(I + "twins_white_1119.json", "high_twin"), 0.46),
         ("pvf28", J(I + "llp_hotspot_pvf_1121.json", "drop"), 0.26), ("relwhite47", J(I + "llp_hotspot_relwhite_1122.json", "drop"), 0.49),
         ("border27", J(I + "llp_hotspot_border_1130.json", "drop"), 0.93), ("edgeadd70", J(I + "llp_hotspot_borderadd_1130.json", "add"), 0.0),
         ("cl1_twin110", J(I + "explore_1201.json", "style1_twin"), 0.56), ("cl0_twin96", J(I + "llp_hotspot_twins_1201b.json", "drop"), 0.50)]
    return G


def probe(args):
    from scipy.stats import spearmanr
    from shapely.geometry import Polygon
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    D = np.load(args.feats, allow_pickle=True)
    y, g = D["y"], D["group"]
    ref = {(k, int(i)): n for n, (k, i) in enumerate(D["ref"])}
    G = measured_groups()
    sub = json.load(open(args.submission)); mods = json.load(open(args.modules))["frames"]
    marks = []
    for k, objs in sub.items():
        if (k, 0) not in ref:
            continue
        mp = [Polygon(m["points"]) for m in mods[k]]
        for o in objs:
            if o["label"] == "hotspot":
                p = Polygon(o["points"]); io = [p.intersection(m).area / p.union(m).area for m in mp]
                if max(io) > 0.5:
                    marks.append((k, int(np.argmax(io))))
    member = {}
    for name, mem, rate in G:
        for v in mem:
            member.setdefault(v, []).append((name, rate))
    print(f"{len(marks)} current new-site marks; {len(G)} measured groups")
    for kind in ("mod", "ctx", "both"):
        X = np.hstack([D["train_mod"], D["train_ctx"]]) if kind == "both" else D[f"train_{kind}"]
        T = np.hstack([D["test_mod"], D["test_ctx"]]) if kind == "both" else D[f"test_{kind}"]
        mu, sd = X.mean(0), X.std(0) + 1e-6
        X, T = (X - mu) / sd, (T - mu) / sd
        cv = []
        for h in (0, 1, 2):
            clf = LogisticRegression(C=args.C, class_weight="balanced", max_iter=3000).fit(X[g != h], y[g != h])
            cv.append(roc_auc_score(y[g == h], clf.decision_function(X[g == h])))
        clf = LogisticRegression(C=args.C, class_weight="balanced", max_iter=3000).fit(X, y)
        s = clf.decision_function(T)
        rates, means, ns = [], [], []
        for name, mem, rate in G:
            v = [s[ref[m]] for m in mem if m in ref]
            rates.append(rate); means.append(float(np.mean(v))); ns.append(len(v))
        rho, p = spearmanr(rates, means)
        lo = [s[ref[m]] for name, mem, rate in G if rate <= 0.31 for m in mem if m in ref]
        hi = [s[ref[m]] for name, mem, rate in G if rate >= 0.51 for m in mem if m in ref]
        auc_lh = roc_auc_score([0] * len(lo) + [1] * len(hi), lo + hi)
        ms = np.array([s[ref[m]] for m in marks])
        order = np.argsort(ms)[:args.tail]
        tail = [marks[j] for j in order]
        known = [member[t] for t in tail if t in member]
        kr = [np.mean([r for _, r in v]) for v in known]
        print(f"\n[{kind}] training scene-group AUC (held-out group 0/1/2): {' / '.join(f'{a:.3f}' for a in cv)}")
        print(f"  measured groups: Spearman(group mean score, measured rate) rho {rho:+.2f} (p {p:.3f}); "
              f"mark-level AUC low groups (<=0.31) vs high (>=0.51) {auc_lh:.3f}")
        for (name, _, rate), m, n in sorted(zip(G, means, ns), key=lambda t: t[0][2]):
            print(f"    {name:12s} rate {rate:4.2f}  n {n:4d}  mean score {m:+.2f}")
        print(f"  lowest {args.tail} of the {len(marks)} marks: {len(known)} in measured groups (mean measured rate "
              f"{np.mean(kr) if kr else float('nan'):.2f}), {args.tail - len(known)} never measured; "
              f"marks' score median {np.median(ms):+.2f}, tail max {ms[order[-1]]:+.2f}")
        json.dump({"_how": f"src/hot_ctx_probe.py probe ({kind}, C {args.C}) on {args.feats}", "tail": [list(t) for t in tail]},
                  open(os.path.join(os.path.dirname(args.feats), f"tail_{kind}.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "probe"])
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds_groups.json")
    ap.add_argument("--modules", default="outputs/ir/hot_cls_test.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--model", default=os.path.expanduser(
        "~/.cache/huggingface/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="outputs/ir/ctx_probe")
    ap.add_argument("--feats", default="outputs/ir/ctx_probe/feats_dinov2-base.npz")
    ap.add_argument("--submission", default="outputs/BEST_submission.json")
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--tail", type=int, default=150)
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else probe(a)


if __name__ == "__main__":
    main()
