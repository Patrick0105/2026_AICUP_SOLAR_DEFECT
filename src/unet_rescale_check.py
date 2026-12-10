"""Held-out check of re-running the U-Net at the scale the modules need."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from detect_seg import DEFAULTS, instances
from ensemble import load_models, mean_maps
from kit_tiou import align, f1, match_outlines, poly
from make_final import unet_pass
from yolo_split import merged_replacements, module_size


def rescaled_instances(models, gray, cfg, device, sc):
    u = cfg["unet"]
    maps = mean_maps(models, gray, device, infer_scale=sc)
    objs = instances(maps, "IR", t_fg=u["t_fg"], t_inner=u["t_inner"]["IR"], t_anom=1.0,
                     min_area=int(DEFAULTS["min_area"] * sc * sc), min_side=max(2, int(DEFAULTS["min_side"] * sc)))
    return [[[x / sc, y / sc] for x, y in o["points"]] for o in objs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.json")
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds_groups.json")
    ap.add_argument("--held", type=int, default=1)
    ap.add_argument("--yolo", default="outputs/yolo/hot_g1_val.json")
    ap.add_argument("--max-scale", type=float, default=4.0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    folds = json.load(open(args.folds))
    Y = json.load(open(args.yolo))
    if "frames" in Y:
        Y = {iid: {"quads": [q for q, c, cf in inst], "conf": [cf for q, c, cf in inst]} for iid, inst in Y["frames"].items()}
    models = load_models([cfg["models"]["ir"]], args.device)
    sets = {k: [] for k in ("unet", "lattice", "unet_rescaled", "avg(lattice,rescaled)")}
    merged_sets = {k: [] for k in sets}
    n_m = n_rep = 0
    files = sorted(f for f in glob.glob(os.path.join(args.root, "IR", "label", "*.json"))
                   if folds.get(os.path.basename(f)[:-5]) == args.held and os.path.basename(f)[:-5] in Y)
    for f in files:
        iid = os.path.basename(f)[:-5]
        gts = [s["points"] for s in json.load(open(f, encoding="utf-8"))["shapes"]
               if s["label"] in ("solar_panel", "hotspot", "crack") and len(s["points"]) >= 3]
        gray = cv2.imread(os.path.join(args.root, "IR", "image", f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE)
        quads = [o["points"] for o in unet_pass([*models], gray, "IR", cfg, args.device)]
        lat = merged_replacements(quads, Y[iid]["quads"], Y[iid]["conf"], lattice_fit=True, snap=0.5)
        out = {k: [] for k in sets}
        if lat:
            n_m += len(lat)
            inst = [q for qs in lat.values() for q in qs]
            side = module_size(inst)[0]
            sc = float(np.clip(cfg["unet"]["target_side"] / max(side, 1e-3), 1.0, args.max_scale))
            rq = rescaled_instances(models, gray, cfg, args.device, sc)
            RP = [poly(q) for q in rq]
        for i, q in enumerate(quads):
            if i not in lat:
                for k in out:
                    out[k].append(q)
                continue
            u = poly(q)
            inside = [rq[j] for j, p in enumerate(RP) if p.area < 0.7 * u.area and u.contains(p.centroid)]
            res = inside if len(inside) >= 2 else lat[i]
            n_rep += len(inside) >= 2
            m = match_outlines(lat[i], res, 0.6, "swap")
            avg = [((np.float64(c) + align(r, c)) / 2).tolist() if r is not None else c for c, r in zip(lat[i], m)]
            out["unet"].append(q); out["lattice"] += lat[i]; out["unet_rescaled"] += res; out["avg(lattice,rescaled)"] += avg
        for k in sets:
            sets[k].append((gts, out[k]))
            if lat:
                merged_sets[k].append((gts, out[k]))
    for k in sets:
        a = f1([([poly(g) for g in gts], [poly(q) for q in qs]) for gts, qs in sets[k]])
        b = f1([([poly(g) for g in gts], [poly(q) for q in qs]) for gts, qs in merged_sets[k]])
        print(f"IR {k:22s}: all frames F1 {a['F1']:.4f} (preds {a['n_pred']}) | merged frames F1 {b['F1']:.4f} "
              f"(P {b['P']:.4f}, R {b['R']:.4f}, preds {b['n_pred']}, labels {b['n_gt']})", flush=True)
    print(f"U-Net rescale best: {n_m} merged quads in {len(merged_sets['unet'])} of {len(files)} held-out frames; "
          f"{n_rep} replaced by rescaled U-Net instances", flush=True)


if __name__ == "__main__":
    main()
