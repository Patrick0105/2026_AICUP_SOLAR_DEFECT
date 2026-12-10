"""Add crack boxes for re-filmed cracked panels missed near the frame border or at another zoom."""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np


def side_lengths(q):
    a = np.array(q, float)
    d = np.linalg.norm(a - np.roll(a, -1, axis=0), axis=1)
    return (d[0] + d[2]) / 2, (d[1] + d[3]) / 2


def group_by_size(boxes, tol=.08):
    groups = []
    for b in boxes:
        w, h = sorted(side_lengths(b[1]))
        for g in groups:
            if abs(w / g["w"] - 1) < tol and abs(h / g["h"] - 1) < tol:
                g["boxes"].append(b)
                break
        else:
            groups.append({"w": w, "h": h, "boxes": [b]})
    return groups


def crop_at(gray, c, w, h):
    M = np.float32([[1, 0, w / 2 - c[0]], [0, 1, h / 2 - c[1]]])
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR)


def best_match(gray, tmpl, scales):
    best = (-1.0, None, 1.0)
    for s in scales:
        t = cv2.resize(tmpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        if t.shape[0] >= gray.shape[0] or t.shape[1] >= gray.shape[1]:
            continue
        r = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
        _, v, _, loc = cv2.minMaxLoc(r)
        if v > best[0]:
            best = (float(v), (loc[0] + t.shape[1] / 2, loc[1] + t.shape[0] / 2), s)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--sites-file", default="outputs/ir/sites.json")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--unet-threshold", type=float, default=.7)
    ap.add_argument("--p90-threshold", type=float, default=.5)
    ap.add_argument("--min-group", type=int, default=5)
    ap.add_argument("--inset", type=float, default=.06)
    ap.add_argument("--margin", type=float, default=.02)
    ap.add_argument("--max-share", type=float, default=.02)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cache, site = json.load(open(args.cache)), json.load(open(args.sites_file))
    frames = [k for k in sorted(cache) if "/EO/" in k and site.get(os.path.basename(k)) == "old"]
    gray = {k: cv2.imread(os.path.join(args.test_root, k), cv2.IMREAD_GRAYSCALE).astype(np.float32) for k in frames}
    boxes = []
    for k in frames:
        c = cache[k]
        for q, sc, p in zip(c["quads"], c["scores"], c["p90"] or [0] * len(c["quads"])):
            if sc > args.unet_threshold or p > args.p90_threshold:
                boxes.append((k, q))
    out = {}
    for g in group_by_size(boxes):
        if len(g["boxes"]) < args.min_group:
            continue
        w, h = [int(round(np.median([sorted(side_lengths(q))[i] for _, q in g["boxes"]]))) for i in (0, 1)]
        crops = []
        for k, q in g["boxes"]:
            a = np.array(q, float)
            portrait = np.ptp(a[:, 1]) > np.ptp(a[:, 0])
            crops.append(crop_at(gray[k], a.mean(0), *((w, h) if portrait else (h, w))))
        shapes = {c.shape for c in crops}
        if len(shapes) > 1:
            print(f"group {w}x{h}: mixed orientation, skipped")
            continue
        T = np.median(np.array(crops), axis=0).astype(np.float32)
        d = int(round(args.inset * min(T.shape)))
        T = T[d:-d, d:-d]
        own = {k for k, _ in g["boxes"]}
        scores = {k: best_match(gray[k], T, (.9, .95, 1., 1.05, 1.1)) for k in frames}
        thr = min(scores[k][0] for k in own) - args.margin
        hits = sorted((k for k in frames if k not in own and scores[k][0] >= thr), key=lambda k: -scores[k][0])
        rest = max((scores[k][0] for k in frames if k not in own and k not in hits), default=0)
        if len(hits) > args.max_share * (len(frames) - len(own)):
            print(f"group {w}x{h}: {len(own)} frames, threshold {thr:.3f}, {len(hits)} matches: not specific, left out")
            continue
        print(f"group {w}x{h}: {len(own)} frames, own NCC {min(scores[k][0] for k in own):.3f}-{max(scores[k][0] for k in own):.3f}, "
              f"threshold {thr:.3f}, next frame below it {rest:.3f}, {len(hits)} siblings:")
        for k in hits:
            s, c, z = scores[k]
            print(f"  {os.path.basename(k)} NCC {s:.3f} scale {z:.2f} at ({c[0]:.0f}, {c[1]:.0f})")
            out.setdefault(k, []).append([round(c[0], 1), round(c[1], 1)])
    json.dump(out, open(args.out, "w"), indent=0)
    print(f"{sum(len(v) for v in out.values())} points in {len(out)} frames -> {args.out}")


if __name__ == "__main__":
    main()
