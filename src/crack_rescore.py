"""Re-decide cracks on every EO panel at the scale cracks were learned at."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch

from detect_seg import pad_to
from ensemble import load_models

CRACK_SIDE = 277.0
TILE = 1536
OVERLAP = 192


def quad_side(pts):
    return min(cv2.minAreaRect(np.asarray(pts, np.float32))[1])


@torch.no_grad()
def anomaly_map(model, gray, scale, device):
    h, w = gray.shape
    H, W = int(round(h * scale)), int(round(w * scale))
    big = gray if scale == 1.0 else cv2.resize(gray, (W, H), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((H, W), np.float32)
    step = TILE - 2 * OVERLAP
    ys = list(range(0, max(H - TILE, 0) + 1, step)) or [0]
    xs = list(range(0, max(W - TILE, 0) + 1, step)) or [0]
    if ys[-1] + TILE < H:
        ys.append(H - TILE)
    if xs[-1] + TILE < W:
        xs.append(W - TILE)
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(y0 + TILE, H), min(x0 + TILE, W)
            t = torch.from_numpy(big[y0:y1, x0:x1].astype(np.float32) / 255.0)[None, None].to(device)
            t, th, tw = pad_to(t)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device.startswith("cuda")):
                lg = model(t)
            an = torch.sigmoid(lg.float())[0, 2, :th, :tw].cpu().numpy()
            cy0 = 0 if y0 == 0 else OVERLAP
            cx0 = 0 if x0 == 0 else OVERLAP
            cy1 = th if y1 == H else th - OVERLAP
            cx1 = tw if x1 == W else tw - OVERLAP
            out[y0 + cy0:y0 + cy1, x0 + cx0:x0 + cx1] = an[cy0:cy1, cx0:cx1]
    return out


def quad_stats(an, quad):
    q = np.asarray(quad, np.float32)
    x0, y0 = np.floor(q.min(0)).astype(int)
    x1, y1 = np.ceil(q.max(0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, an.shape[1]), min(y1, an.shape[0])
    if x1 <= x0 or y1 <= y0:
        return None
    mk = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mk, [np.round(q - [x0, y0]).astype(np.int32)], 1)
    v = an[y0:y1, x0:x1][mk > 0]
    if not v.size:
        return None
    return {"mean": float(v.mean()), "max": float(v.max()),
            "p90": float(np.percentile(v, 90)), "p99": float(np.percentile(v, 99))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="submission whose solar_panel quads to score")
    ap.add_argument("--test-root", default="test_set")
    ap.add_argument("--ckpt", default="outputs/models/EO_x1_last.pt")
    ap.add_argument("--crack-side", type=float, default=CRACK_SIDE)
    ap.add_argument("--max-scale", type=float, default=4.0)
    ap.add_argument("--downscale-above", type=float, default=0.0,
                    help="also shrink frames whose median panel exceeds this (301 = largest "
                         "training crack panel, 90th pct); 0 disables")
    ap.add_argument("--min-scale-trigger", type=float, default=200.0,
                    help="frames whose median panel side is at least this stay at 1x")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th EO frame from i")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sub = json.load(open(args.sub, encoding="utf-8"))
    model = load_models([args.ckpt], args.device)[0]
    res = {}
    i, n_sh = (int(x) for x in args.shard.split("/"))
    keys = sorted(k for k in sub if "/EO/" in k)[i::n_sh]
    for n, k in enumerate(keys):
        quads = [o["points"] for o in sub[k] if o["label"] == "solar_panel"]
        if not quads:
            res[k] = {"scale": None, "side": None, "panels": []}
            continue
        side = float(np.median([quad_side(q) for q in quads]))
        if side < args.min_scale_trigger:
            scale = float(np.clip(args.crack_side / side, 1.0, args.max_scale))
        elif args.downscale_above and side > args.downscale_above:
            scale = float(max(args.crack_side / side, 0.5))
        else:
            scale = 1.0
        path = os.path.join(args.test_root, k.split("/", 1)[1])
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        an = anomaly_map(model, gray, scale, args.device)
        panels = []
        for q in quads:
            s = quad_stats(an, np.asarray(q, np.float32) * scale)
            panels.append({"points": q, **(s or {"mean": 0.0, "max": 0.0, "p90": 0.0, "p99": 0.0})})
        res[k] = {"scale": scale, "side": side, "panels": panels}
        if n % 50 == 0:
            print(f"{n}/{len(keys)} {k} side {side:.0f}px scale {scale:.2f} "
                  f"max-of-max {max(p['max'] for p in panels):.3f}", flush=True)
    json.dump(res, open(args.out, "w"), ensure_ascii=False)
    print("->", args.out)


if __name__ == "__main__":
    main()
