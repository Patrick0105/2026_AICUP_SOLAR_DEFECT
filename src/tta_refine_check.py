"""Flip test-time augmentation of the U-Net maps and outline extraction."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from shapely.geometry import Polygon

from detect_seg import DEFAULTS, instances, predict_maps
from ensemble import load_models
from make_final import unet_pass


def poly(pts):
    p = Polygon(pts)
    return p if p.is_valid else p.buffer(0)


def fg_map(models, gray, device, sc, tta):
    acc = None
    for m in models:
        variants = [(False, False)] + ([(True, False), (False, True), (True, True)] if tta else [])
        for fh, fv in variants:
            g = gray[:, ::-1] if fh else gray
            g = g[::-1] if fv else g
            p = predict_maps(m, np.ascontiguousarray(g), device, infer_scale=sc)[0]
            if fv: p = p[::-1]
            if fh: p = p[:, ::-1]
            acc = p if acc is None else acc + p
    return acc / (len(models) * (4 if tta else 1))


def tta_maps(models, gray, device, sc, dihedral=False, scales=(1.0,)):
    acc, n = None, 0
    h, w = int(round(gray.shape[0] * sc)), int(round(gray.shape[1] * sc))
    for m in models:
        for f in scales:
            for tr in ((False, True) if dihedral else (False,)):
                for fh, fv in ((False, False), (True, False), (False, True), (True, True)):
                    g = gray.T if tr else gray
                    g = g[:, ::-1] if fh else g
                    g = g[::-1] if fv else g
                    p = predict_maps(m, np.ascontiguousarray(g), device, infer_scale=sc * f)
                    if fv: p = p[:, ::-1]
                    if fh: p = p[:, :, ::-1]
                    if tr: p = p.transpose(0, 2, 1)
                    p = np.ascontiguousarray(p)
                    if p.shape[1:] != (h, w):
                        p = np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in p])
                    acc = p if acc is None else acc + p
                    n += 1
    return acc / n


def tta_swap(quads, models, gray, mod, cfg, device, sc, min_iou=0.7, dihedral=False, scales=(1.0,), quad_lines=False):
    u = cfg["unet"]
    th = dict(DEFAULTS); th.update({"t_fg": u["t_fg"], "t_inner": u["t_inner"][mod], "t_anom": 1.0})
    objs = instances(tta_maps(models, gray, device, sc, dihedral, scales), mod, t_fg=th["t_fg"], t_inner=th["t_inner"], t_anom=1.0,
                     min_area=int(th["min_area"] * sc * sc), min_side=max(2, int(th["min_side"] * sc)),
                     quad_lines=quad_lines)
    tq = [poly([[x / sc, y / sc] for x, y in o["points"]]) for o in objs]
    tl = [[[x / sc, y / sc] for x, y in o.get("points_lines", o["points"])] for o in objs]
    out, swapped = [], 0
    for q in quads:
        pq = poly(q)
        best, bi = 0.0, -1
        for i, t in enumerate(tq):
            if t.intersects(pq):
                v = t.intersection(pq).area / t.union(pq).area
                if v > best:
                    best, bi = v, i
        if best >= min_iou:
            out.append(tl[bi] if quad_lines else [list(c) for c in list(tq[bi].exterior.coords)[:-1]]); swapped += 1
        else:
            out.append(q)
    return out, swapped


def tta_both(quads, models, gray, mod, cfg, device, sc, min_iou=0.7):
    u = cfg["unet"]
    objs = instances(tta_maps(models, gray, device, sc, True), mod, t_fg=u["t_fg"], t_inner=u["t_inner"][mod], t_anom=1.0,
                     min_area=int(DEFAULTS["min_area"] * sc * sc), min_side=max(2, int(DEFAULTS["min_side"] * sc)),
                     quad_lines=True)
    rects = [[[x / sc, y / sc] for x, y in o["points"]] for o in objs]
    lines = [[[x / sc, y / sc] for x, y in o["points_lines"]] for o in objs]
    tq = [poly(r) for r in rects]
    out_r, out_l = [], []
    for q in quads:
        pq = poly(q)
        best, bi = 0.0, -1
        for i, t in enumerate(tq):
            if t.intersects(pq):
                v = t.intersection(pq).area / t.union(pq).area
                if v > best:
                    best, bi = v, i
        out_r.append(rects[bi] if best >= min_iou else q)
        out_l.append(lines[bi] if best >= min_iou else q)
    return out_r, out_l

def refit(quads, fg, sc, t_fg, margin=0.15):
    h, w = fg.shape
    qs = [np.float32(q) * sc for q in quads]
    cen = np.float32([q.mean(0) for q in qs])
    out = []
    for k, q in enumerate(qs):
        side = np.sqrt(max(cv2.contourArea(q), 1.0))
        x0, y0 = np.clip(q.min(0) - margin * side, 0, None).astype(int)
        x1, y1 = np.minimum(q.max(0) + margin * side + 1, [w, h]).astype(int)
        if x1 - x0 < 3 or y1 - y0 < 3:
            out.append(quads[k]); continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        pts = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float32)
        near = np.argsort(((cen[None] - cen[k]) ** 2).sum(2)[0])[:9]
        d = ((pts[:, None, :] - cen[near][None]) ** 2).sum(2)
        mine = (near[d.argmin(1)] == k).reshape(yy.shape)
        roi = cv2.dilate(np.zeros((y1 - y0, x1 - x0), np.uint8), None)
        m = ((fg[y0:y1, x0:x1] >= t_fg) & mine).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            out.append(quads[k]); continue
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        ys, xs = np.where(lab == big)
        if len(xs) < 0.5 * cv2.contourArea(q):
            out.append(quads[k]); continue
        box = cv2.boxPoints(cv2.minAreaRect(np.stack([xs + x0, ys + y0], 1).astype(np.float32)))
        out.append((box / sc).tolist())
    return out


def matched_iou(quads, gts):
    qs = [poly(q) for q in quads]
    vals = []
    for g in gts:
        best = max((q.intersection(g).area / q.union(g).area for q in qs if q.intersects(g)), default=0.0)
        if best >= 0.5:
            vals.append(best)
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.json")
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds.json")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only-swap", action="store_true", help="skip the refit variants (10-22: both worse than the original)")
    ap.add_argument("--variants", default=None, help="IR only: compare TTA variants, e.g. 'flip4|s0;dihedral8|s0;...' "
                                                     "(models from outputs/models/IR_<name>_last.pt or _swa.pt)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.variants:
        return compare_variants(args)
    cfg = json.load(open(args.config, encoding="utf-8"))
    folds = json.load(open(args.folds))
    held = {"EO": 1, "IR": 0}
    u = cfg["unet"]
    for mod in ("EO", "IR"):
        models = load_models([cfg["models"][mod.lower()]], args.device)
        files = sorted(f for f in glob.glob(os.path.join(args.root, mod, "label", "*.json"))
                       if folds.get(os.path.basename(f)[:-5]) == held[mod])[:args.frames]
        res = {"original": [], "refit 1-pass": [], "refit TTA": [], "TTA instances": []}
        n_swap = n_quads = 0
        for f in files:
            iid = os.path.basename(f)[:-5]
            gts = [poly(s["points"]) for s in json.load(open(f, encoding="utf-8"))["shapes"]]
            gray = cv2.imread(os.path.join(args.root, mod, "image", f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE)
            objs = unet_pass([*models], gray, mod, cfg, args.device)
            quads = [o["points"] for o in objs]
            if len(quads) < 3:
                continue
            side = float(np.median([min(cv2.minAreaRect(np.float32(q))[1]) for q in quads]))
            sc = float(np.clip(u["target_side"] / max(side, 1e-3), 1.0, u["max_scale"]))
            res["original"] += matched_iou(quads, gts)
            if not args.only_swap:
                res["refit 1-pass"] += matched_iou(refit(quads, fg_map(models, gray, args.device, sc, False), sc, u["t_fg"]), gts)
                res["refit TTA"] += matched_iou(refit(quads, fg_map(models, gray, args.device, sc, True), sc, u["t_fg"]), gts)
            swapped_quads, k = tta_swap(quads, models, gray, mod, cfg, args.device, sc)
            res["TTA instances"] += matched_iou(swapped_quads, gts); n_swap += k; n_quads += len(quads)
        for name, v in res.items():
            if not v:
                continue
            v = np.array(v)
            print(f"{mod} {name:13s}: matched panels {len(v)}, mean IoU {v.mean():.4f}, IoU >= 0.9: {np.mean(v >= 0.9):.3f}", flush=True)
        print(f"{mod} best: TTA refit {(np.mean(res['refit TTA']) if res['refit TTA'] else np.nan) - np.mean(res['original']):+.4f}, TTA instances "
              f"{np.mean(res['TTA instances']) - np.mean(res['original']):+.4f} IoU vs original ({n_swap} of {n_quads} quads "
              f"swapped; {len(files)} held-out frames)", flush=True)


VARIANTS = {"flip4": dict(dihedral=False, scales=(1.0,)), "dihedral8": dict(dihedral=True, scales=(1.0,)),
            "flip4x3scales": dict(dihedral=False, scales=(0.9, 1.0, 1.1)),
            "flip4@1.25": dict(dihedral=False, scales=(1.25,)), "flip4@1.5": dict(dihedral=False, scales=(1.5,)),
            "dihedral8@1.25": dict(dihedral=True, scales=(1.25,)), "dihedral8x(1,1.25)": dict(dihedral=True, scales=(1.0, 1.25))}


def model_paths(names):
    out = []
    for n in names.split("+"):
        out.append(f"outputs/models/IR_{n}.pt" if n.endswith(("_swa", "_last", "_best")) else f"outputs/models/IR_{n}_last.pt")
    return out


def compare_variants(args):
    cfg = json.load(open(args.config, encoding="utf-8"))
    folds = json.load(open(args.folds))
    u = cfg["unet"]
    base = load_models([cfg["models"]["ir"]], args.device)
    files = sorted(f for f in glob.glob(os.path.join(args.root, "IR", "label", "*.json"))
                   if folds.get(os.path.basename(f)[:-5]) == 0)[:args.frames]
    specs = [v.split("|") for v in args.variants.split(";")]
    loaded = {names: load_models(model_paths(names), args.device) for _, names in specs}
    res = {"original": []}
    res.update({f"{t}|{n}": [] for t, n in specs})
    for f in files:
        iid = os.path.basename(f)[:-5]
        gts = [poly(s["points"]) for s in json.load(open(f, encoding="utf-8"))["shapes"]]
        gray = cv2.imread(os.path.join(args.root, "IR", "image", f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE)
        quads = [o["points"] for o in unet_pass(base, gray, "IR", cfg, args.device)]
        if len(quads) < 3:
            continue
        side = float(np.median([min(cv2.minAreaRect(np.float32(q))[1]) for q in quads]))
        sc = float(np.clip(u["target_side"] / max(side, 1e-3), 1.0, u["max_scale"]))
        res["original"] += matched_iou(quads, gts)
        for t, n in specs:
            sw, _ = tta_swap(quads, loaded[n], gray, "IR", cfg, args.device, sc, **VARIANTS[t])
            res[f"{t}|{n}"] += matched_iou(sw, gts)
    summary = {}
    for name, v in res.items():
        v = np.array(v)
        summary[name] = float(v.mean())
        print(f"IR {name:40s}: matched panels {len(v)}, mean IoU {v.mean():.4f}, IoU >= 0.9: {np.mean(v >= 0.9):.3f}", flush=True)
    best = max((k for k in summary if k != "original"), key=lambda k: summary[k])
    print(f"IR variants best: {best} mean IoU {summary[best]:.4f} vs original {summary['original']:.4f} "
          f"({summary[best] - summary['original']:+.4f}; {len(files)} held-out frames)", flush=True)
    if args.out:
        json.dump({"summary": summary, "best": best}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
