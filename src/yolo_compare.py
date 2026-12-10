"""Held-out comparison of module outline estimators with the TIoU F1 and matched mean IoU."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from ensemble import load_models
from kit_tiou import f1, match_outlines, poly, scale_quad
from make_final import unet_pass
from tta_refine_check import matched_iou, tta_swap

SCALES = (0.95, 0.96, 0.97, 0.98, 0.99, 1.0, 1.01, 1.02)


def merged(base, alt):
    return [a if a is not None else b for a, b in zip(alt, base)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", required=True)
    ap.add_argument("--config", default="configs/final.json")
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds.json")
    ap.add_argument("--yolo", default=None, help="default outputs/yolo/val_quads_<mod>.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--min-dist", type=int, default=0, help="only held-out frames at least this dHash distance from every training-fold frame (outputs/yolo/heldout_dist.json; the test old site sits at a median 55 IR / 41 EO)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    cfg["unet"]["quad_lines"] = True
    folds = json.load(open(args.folds))
    yolo = json.load(open(args.yolo or f"outputs/yolo/val_quads_{args.mod}.json"))
    held = {"EO": 1, "IR": 0}[args.mod]
    u = cfg["unet"]
    models = load_models([cfg["models"][args.mod.lower()]], args.device)
    files = sorted(f for f in glob.glob(os.path.join(args.root, args.mod, "label", "*.json"))
                   if folds.get(os.path.basename(f)[:-5]) == held and os.path.basename(f)[:-5] in yolo)
    if args.min_dist:
        dist = json.load(open("outputs/yolo/heldout_dist.json"))[args.mod]
        files = [f for f in files if dist[os.path.basename(f)[:-5]] >= args.min_dist]
    sets = {}
    n_sw = {}
    for n, f in enumerate(files):
        iid = os.path.basename(f)[:-5]
        gts = [s["points"] for s in json.load(open(f, encoding="utf-8"))["shapes"]
               if s["label"] in ("solar_panel", "hotspot", "crack") and len(s["points"]) >= 3]
        gray = cv2.imread(os.path.join(args.root, args.mod, "image", f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE)
        objs = unet_pass([*models], gray, args.mod, cfg, args.device)
        quads = [o["points"] for o in objs]
        lines = [o.get("points_lines", o["points"]) for o in objs]
        y, y4 = yolo[iid]["quads"], yolo[iid]["quads4"]
        cand = {"unet": quads, "lines": lines, "yolo": y, "yolo4": y4}
        if len(quads) >= 3:
            side = float(np.median([min(cv2.minAreaRect(np.float32(q))[1]) for q in quads]))
            sc = float(np.clip(u["target_side"] / max(side, 1e-3), 1.0, u["max_scale"]))
            tq, _ = tta_swap(quads, models, gray, args.mod, cfg, args.device, sc, dihedral=True)
        else:
            tq = quads
        cand["tta"] = tq
        for name, base in (("unet", quads), ("tta", tq), ("lines", lines)):
            for yn, yq in (("", y), ("4", y4)):
                for mode in ("swap", "avg"):
                    alt = match_outlines(base, yq, 0.7, mode)
                    key = f"{mode}{yn}({name})"
                    cand[key] = merged(base, alt)
                    n_sw[key] = n_sw.get(key, 0) + sum(a is not None for a in alt)
        for k, v in cand.items():
            sets.setdefault(k, []).append((gts, v))
        if n % 50 == 0:
            print(f"{n}/{len(files)} {iid}: unet {len(quads)}, yolo {len(y)}, labels {len(gts)}", flush=True)
    n_unet = sum(len(q) for _, q in sets["unet"])
    res = {}
    for k, fr in sets.items():
        row = {}
        for s in SCALES:
            sc_fr = [([poly(g) for g in gts], [poly(scale_quad(q, s)) for q in qs]) for gts, qs in fr]
            m = f1(sc_fr)
            v = np.array(sum((matched_iou([scale_quad(q, s) for q in qs], [poly(g) for g in gts]) for gts, qs in fr), []))
            m.update(iou=float(v.mean()) if len(v) else 0.0, iou90=float(np.mean(v >= 0.9)) if len(v) else 0.0)
            row[str(s)] = m
        best = max(SCALES, key=lambda s: row[str(s)]["F1"])
        res[k] = {"scales": row, "best_scale": best, "swapped": n_sw.get(k)}
        r1, rb = row["1.0"], row[str(best)]
        print(f"{args.mod} {k:14s}: F1 x1.0 {r1['F1']:.4f} (IoU {r1['iou']:.4f}, >=0.9 {r1['iou90']:.3f}, preds {r1['n_pred']}) | "
              f"best x{best} F1 {rb['F1']:.4f} (IoU {rb['iou']:.4f})" + (f" | swapped {n_sw[k]} of {n_unet}" if k in n_sw else ""),
              flush=True)
    json.dump({"frames": len(files), "methods": res}, open(args.out, "w"), indent=1)
    ref = res["tta" if args.mod == "IR" else "unet"]
    top = max(res, key=lambda k: max(r["F1"] for r in res[k]["scales"].values()))
    print(f"YOLO compare {args.mod} best: {top} F1 {max(r['F1'] for r in res[top]['scales'].values()):.4f} vs "
          f"{'tta' if args.mod == 'IR' else 'unet'} {max(r['F1'] for r in ref['scales'].values()):.4f} (best scale each; "
          f"{len(files)} held-out frames) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
