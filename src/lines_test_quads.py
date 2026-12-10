"""Four-fitted-edge outlines for every cached test quad."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from ensemble import load_models
from kit_tiou import match_outlines
from make_final import unet_pass
from tta_refine_check import tta_both


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.json")
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--test-root", default="test_set")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mods", default="EO,IR")
    ap.add_argument("--tta", default=None, help="also write the fitted edges of the 8-way TTA instances here (IR)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    cfg["unet"]["quad_lines"] = True
    cache = json.load(open(args.cache))
    models = {m: load_models([cfg["models"][m.lower()]], args.device) for m in ("EO", "IR")}
    out, out_t, n_fit, n_same, n_q, n_t = {}, {}, 0, 0, 0, 0
    mods = args.mods.split(",")
    for n, k in enumerate(sorted(cache)):
        mod = "EO" if "/EO/" in k else "IR"
        if mod not in mods:
            continue
        quads = cache[k]["quads"]
        gray = cv2.imread(os.path.join(args.test_root, k), cv2.IMREAD_GRAYSCALE)
        objs = unet_pass([*models[mod]], gray, mod, cfg, args.device)
        rects = [o["points"] for o in objs]
        lines = {json.dumps(o["points"]): o.get("points_lines") for o in objs}
        same = match_outlines(quads, rects, 0.98, "swap")
        row = []
        for q, r in zip(quads, same):
            l = lines.get(json.dumps(r)) if r is not None else None
            row.append(None if l is None or l == r else l)
        out[k] = row
        if args.tta and mod == "IR":
            if len(quads) >= 3:
                side = float(np.median([min(cv2.minAreaRect(np.float32(q))[1]) for q in quads]))
                sc = float(np.clip(cfg["unet"]["target_side"] / max(side, 1e-3), 1.0, cfg["unet"]["max_scale"]))
                _, tl = tta_both(quads, models[mod], gray, mod, cfg, args.device, sc)
                out_t[k] = [None if a is q else [[round(x, 2), round(y, 2)] for x, y in a] for a, q in zip(tl, quads)]
            else:
                out_t[k] = [None] * len(quads)
            n_t += sum(a is not None for a in out_t[k])
        n_same += sum(r is not None for r in same); n_fit += sum(x is not None for x in row); n_q += len(quads)
        if n % 100 == 0:
            print(f"{n}/{len(cache)} {k}: {len(quads)} cached, {len(rects)} re-run, {sum(x is not None for x in row)} fitted",
                  flush=True)
    json.dump(out, open(args.out, "w"))
    if args.tta:
        json.dump(out_t, open(args.tta, "w"))
        print(f"lines quads TTA: {n_t} IR quads with fitted edges of a TTA instance -> {args.tta}", flush=True)
    print(f"lines quads best: {n_q} cached test quads, {n_same} reproduced by the re-run, {n_fit} with fitted edges "
          f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
