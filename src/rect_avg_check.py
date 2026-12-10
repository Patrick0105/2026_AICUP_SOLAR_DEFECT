"""Held-out check of rectangle corner averages across outline estimators."""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from ensemble import load_models
from kit_tiou import align, f1, match_outlines, poly, scale_quad
from make_final import unet_pass
from tta_refine_check import tta_swap
from yolo_split import merged_replacements

SCALES = (0.98, 0.99, 1.0, 1.01, 1.02)


def load_dump(path):
    d = json.load(open(path))
    if "frames" in d:
        d = {iid: {"quads": [q for q, c, cf in inst], "conf": [cf for q, c, cf in inst]} for iid, inst in d["frames"].items()}
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.json")
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds_groups.json")
    ap.add_argument("--held", type=int, default=1)
    ap.add_argument("--y11m", default="outputs/yolo/hot_g1_val.json")
    ap.add_argument("--y11l", default="outputs/yolo/l11_g1_val.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--obb", default=None, help="YOLO-OBB boxes of the held-out frames (src/yolo_obb_infer.py) as one more estimator")
    ap.add_argument("--combos", default=None, help="only these mixes, e.g. y11l+mrcnn,y11l+mrcnn+obb (with --dumps)")
    ap.add_argument("--dumps", action="append", default=[], help="name=path: more held-out dumps ({frame: {quads}}, e.g. "
                                                                 "src/m2f_infer.py); then every combination is scored")
    ap.add_argument("--refine", default=None, help="src/quad_refine.py weights: every combination is also scored "
                                                   "after the learned refinement (name +refNN, NN = blend weight in %%)")
    ap.add_argument("--refine-alphas", default="1", help="blend weights of the refined corners, e.g. 0.25,0.5,1")
    ap.add_argument("--extra", default="", help="more U-Net IR models as estimators, e.g. rep1,rep2,rep3 "
                                                "(outputs/models/IR_<name>_last.pt); then only the named sets are scored")
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    folds = json.load(open(args.folds))
    Ym, Yl = load_dump(args.y11m), load_dump(args.y11l)
    models = load_models([cfg["models"]["ir"]], args.device)
    u = cfg["unet"]
    extra = [e for e in args.extra.split(",") if e]
    extra_models = {e: load_models([f"outputs/models/IR_{e}_last.pt"], args.device) for e in extra}
    est_names = ("unet", "tta", "y11m", "y11l")
    combos = [c for r in (1, 2, 3, 4) for c in itertools.combinations(est_names, r)]
    Yo = json.load(open(args.obb)) if args.obb else None
    X = {n: load_dump(p) for n, p in (e.split("=", 1) for e in args.dumps)}
    if X:
        names = ("unet", "tta", "y11l") + (("obb",) if Yo else ()) + tuple(X)
        combos = [c for r in range(1, len(names) + 1) for c in itertools.combinations(names, r)]
        if args.combos:
            combos = [tuple(c.split("+")) for c in args.combos.split(",")]
    elif Yo:
        base = ("unet", "tta", "y11l")
        combos = [base, base + ("obb",), ("obb",), ("unet", "obb"), ("unet", "y11l", "obb"), ("tta", "y11l", "obb"),
                  base + ("obb",) + tuple(e for e in extra), ("unet",) + tuple(extra) + ("obb",)]
    elif extra:
        base = ("unet", "tta", "y11l")
        combos = [base, ("unet",) + tuple(extra), base + tuple(extra)] + [base + tuple(extra[:i]) for i in range(1, len(extra))] \
                 + [("unet", "y11l") + tuple(extra), ("unet",) + tuple(extra[:1]), ("unet",)]
    sets = {c: [] for c in combos}
    R = None
    if args.refine:
        from quad_refine import make_refiner
        R = make_refiner(args.refine, args.device)
        alphas = [float(a) for a in args.refine_alphas.split(",")]
        sets.update({c + (f"ref{int(round(a * 100))}",): [] for c in combos for a in alphas})
    n_frames = 0
    for f in sorted(glob.glob(os.path.join(args.root, "IR", "label", "*.json"))):
        iid = os.path.basename(f)[:-5]
        if folds.get(iid) != args.held or iid not in Ym or iid not in Yl:
            continue
        gray = cv2.imread(os.path.join(args.root, "IR", "image", f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE)
        quads = [o["points"] for o in unet_pass([*models], gray, "IR", cfg, args.device)]
        if len(quads) < 3 or merged_replacements(quads, Ym[iid]["quads"], Ym[iid]["conf"]):
            continue
        n_frames += 1
        gts = [s["points"] for s in json.load(open(f, encoding="utf-8"))["shapes"]
               if s["label"] in ("solar_panel", "hotspot", "crack") and len(s["points"]) >= 3]
        side = float(np.median([min(cv2.minAreaRect(np.float32(q))[1]) for q in quads]))
        sc = float(np.clip(u["target_side"] / max(side, 1e-3), 1.0, u["max_scale"]))
        tq, _ = tta_swap(quads, models, gray, "IR", cfg, args.device, sc, dihedral=True)
        est = {"unet": quads, "tta": tq,
               "y11m": match_outlines(quads, Ym[iid]["quads"], 0.7, "swap"),
               "y11l": match_outlines(quads, Yl[iid]["quads"], 0.7, "swap")}
        if Yo:
            est["obb"] = match_outlines(quads, Yo[iid]["quads"], 0.7, "swap") if iid in Yo else [None] * len(quads)
        for n, D in X.items():
            est[n] = match_outlines(quads, D[iid]["quads"], 0.7, "swap") if iid in D else [None] * len(quads)
        for e, mdl in extra_models.items():
            est[e] = match_outlines(quads, [o["points"] for o in unet_pass([*mdl], gray, "IR", cfg, args.device)], 0.7, "swap")
        for c in combos:
            out = []
            for i, q in enumerate(quads):
                parts = [est[n][i] for n in c if est[n][i] is not None]
                if not parts:
                    out.append(q); continue
                ref = parts[0]
                out.append((sum(align(p, ref) for p in parts) / len(parts)).tolist())
            sets[c].append((gts, out))
            if R:
                rq = R(gray, out)
                for a in alphas:
                    sets[c + (f"ref{int(round(a * 100))}",)].append(
                        (gts, [q if r is None else ((1 - a) * np.float64(q) + a * align(r, q)).tolist()
                               for q, r in zip(out, rq)]))
    rows = []
    for c, fr in sets.items():
        best = max((f1([([poly(g) for g in gts], [poly(scale_quad(q, s)) for q in qs]) for gts, qs in fr])["F1"], s) for s in SCALES)
        rows.append((best[0], best[1], "+".join(c)))
    for v, s, name in sorted(rows, reverse=True):
        print(f"IR {name:22s}: F1 {v:.4f} at x{s}", flush=True)
    print(f"rect avg best: {n_frames} held-out frames without merges", flush=True)


if __name__ == "__main__":
    main()
