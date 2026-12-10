"""Run trained segmentation models over a split and write a submission."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import torch

import cv2 as _cv2
import numpy as _np

from data import ids_for_fold, submission_key
from detect_seg import DEFAULTS, MAX_SCALE, TARGET_SIDE, instances
from ensemble import load_models, mean_maps
from model import UNet


def load_thresholds(path, which="best"):
    if not path or not os.path.exists(path):
        return dict(DEFAULTS)
    d = json.load(open(path))
    r = d[which]
    t = dict(DEFAULTS)
    t.update({"t_fg": r["t_fg"], "t_inner": r["t_inner"], "t_anom": r["t_anom"]})
    return t


def detect_adaptive(models, gray, modality, device, th, target=TARGET_SIDE,
                    max_scale=MAX_SCALE, adaptive=True, anom_at_native=False):
    first = instances(mean_maps(models, gray, device), modality, **th)
    if not adaptive or not first:
        return first
    sides = [min(_cv2.minAreaRect(_np.asarray(o["points"], _np.float32))[1]) for o in first]
    side = float(_np.median(sides))
    if side <= 0:
        return first
    sc = float(_np.clip(target / side, 1.0, max_scale))
    if sc <= 1.0:
        return reclassify_native(models, gray, modality, device, first, th) \
            if anom_at_native else first

    maps = mean_maps(models, gray, device, infer_scale=sc)
    objs = instances(maps, modality, t_fg=th["t_fg"], t_inner=th["t_inner"],
                     t_anom=th["t_anom"], min_area=int(th["min_area"] * sc * sc),
                     min_side=max(2, int(th["min_side"] * sc)),
                     max_aspect=th.get("max_aspect", 6.0),
                     max_objects=th.get("max_objects", 500),
                     seed_min_frac=th.get("seed_min_frac", 0.05),
                     anom_stat=th.get("anom_stat", "mean"),
                     return_score=th.get("return_score", False),
                     quad_lines=th.get("quad_lines", False))
    for o in objs:
        o["points"] = [[round(x / sc, 2), round(y / sc, 2)] for x, y in o["points"]]
        if "points_lines" in o:
            o["points_lines"] = [[round(x / sc, 2), round(y / sc, 2)] for x, y in o["points_lines"]]
    if anom_at_native:
        objs = reclassify_native(models, gray, modality, device, objs, th)
    return objs


def reclassify_native(models, gray, modality, device, objs, th):
    from detect_seg import ANOMALY_CLASS
    maps = mean_maps(models, gray, device)
    an = maps[2]
    stat = th.get("anom_stat", "mean")
    for o in objs:
        q = _np.asarray(o["points"], _np.int32)
        mk = _np.zeros(gray.shape, _np.uint8)
        _cv2.fillPoly(mk, [q], 1)
        v = an[mk > 0]
        if v.size == 0:
            o["label"] = "solar_panel"
            continue
        score = float(v.max() if stat == "max" else v.mean())
        o["label"] = ANOMALY_CLASS[modality] if score > th["t_anom"] else "solar_panel"
    return objs


def scale_quad(points, factor):
    if factor == 1.0:
        return points
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    return [[round(cx + (x - cx) * factor, 2), round(cy + (y - cy) * factor, 2)]
            for x, y in points]


def reason_picker(path):
    t = json.load(open(path, encoding="utf-8"))

    def pick(label, eo_crack):
        e = t.get(label)
        if not e:
            return ""
        ctx = e.get("by_context", {})
        key = "eo_crack" if eo_crack else "no_eo_crack"
        return (ctx.get(key) or {}).get("text") or e.get("fallback", "")

    return pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--split", default="train")
    ap.add_argument("--eo-ckpt", required=True, nargs="+",
                    help="one or more EO checkpoints, averaged as an ensemble")
    ap.add_argument("--ir-ckpt", required=True, nargs="+")
    ap.add_argument("--eo-thresholds", default="outputs/models/EO_fold0_thresholds.json")
    ap.add_argument("--ir-thresholds", default="outputs/models/IR_fold0_thresholds.json")
    ap.add_argument("--which", default="best", choices=["best", "best_micro", "best_macro"])
    ap.add_argument("--templates", default="outputs/reason_templates.json")
    ap.add_argument("--groups", default="outputs/scene_groups.json")
    ap.add_argument("--ids-from-fold", type=int, default=None)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eo-scale", type=float, default=1.0)
    ap.add_argument("--ir-scale", type=float, default=1.0)
    ap.add_argument("--no-adaptive", action="store_true",
                    help="disable per-frame inference scaling (not recommended)")
    ap.add_argument("--target-side", type=float, default=TARGET_SIDE)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ids = None
    if args.ids_from_fold is not None:
        groups = json.load(open(args.groups))
        _, ids = ids_for_fold(groups, args.ids_from_fold, args.n_folds)
        print(f"fold {args.ids_from_fold}: {len(ids)} held-out frames")

    pick = reason_picker(args.templates)
    models = {
        "EO": (load_models(args.eo_ckpt, args.device), load_thresholds(args.eo_thresholds, args.which)),
        "IR": (load_models(args.ir_ckpt, args.device), load_thresholds(args.ir_thresholds, args.which)),
    }
    for mod, (ms, th) in models.items():
        print(f"{mod}: {len(ms)} model(s), thresholds fg {th['t_fg']} "
              f"inner {th['t_inner']} anom {th['t_anom']}")

    scales = {"EO": args.eo_scale, "IR": args.ir_scale}
    print(f"polygon scale: EO {scales['EO']} IR {scales['IR']} | "
          f"adaptive inference: {not args.no_adaptive} (target side {args.target_side}px)")
    sub, eo_crack = {}, {}
    for mod in ("EO", "IR"):
        ms, th = models[mod]
        n_obj = n_an = 0
        for p in sorted(glob.glob(os.path.join(args.root, mod, "image", "*.jpg"))):
            iid = os.path.basename(p)[:-4]
            if ids is not None and iid not in ids:
                continue
            gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            objs = detect_adaptive(ms, gray, mod, args.device, th,
                                   target=args.target_side,
                                   adaptive=not args.no_adaptive)
            for o in objs:
                o["points"] = scale_quad(o["points"], scales[mod])
            for o in objs:
                if o["label"] in ("crack", "hotspot"):
                    o["reason"] = pick(o["label"], eo_crack.get(iid, False))
                    n_an += 1
            if mod == "EO":
                eo_crack[iid] = any(o["label"] == "crack" for o in objs)
            sub[submission_key(args.split, mod, iid)] = objs
            n_obj += len(objs)
        print(f"{mod}: {n_obj} objects ({n_an} anomalies) over "
              f"{sum(1 for k in sub if f'/{mod}/' in k)} frames")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(sub, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
