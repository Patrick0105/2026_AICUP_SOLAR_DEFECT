"""Link every new-site IR module to its other views (same physical module in overlapping frames)."""
from __future__ import annotations

import argparse
import collections
import json
import os

import cv2
import numpy as np


def quad_iou(a, b):
    a, b = np.float32(a), np.float32(b)
    ia, _ = cv2.intersectConvexConvex(a, b)
    ua = cv2.contourArea(a) + cv2.contourArea(b) - ia
    return float(ia / ua) if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--pairs", default="outputs/ir/frame_pairs_new.json")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--min-inliers", type=int, default=60)
    ap.add_argument("--min-iou", type=float, default=0.5)
    ap.add_argument("--min-clean", type=float, default=0.6, help="share of projected in-frame modules that must land "
                                                                  "cleanly for the pair to count")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cache = json.load(open(args.cache))
    P = json.load(open(args.pairs))
    keys = P["keys"]
    pairs = [(a, b) for a, b, _, ni in P["pairs"] if ni >= args.min_inliers]
    need = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    orb = cv2.ORB_create(2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    feats, shapes = {}, {}
    for f in need:
        g = cv2.imread(os.path.join(args.test_root, keys[f]), cv2.IMREAD_GRAYSCALE)
        kp, d = orb.detectAndCompute(g, None)
        feats[f] = (np.float32([p.pt for p in kp]), d)
        shapes[f] = g.shape
    views = collections.defaultdict(dict)
    kept = 0
    stats = []
    for a, b in pairs:
        (pa, da), (pb, db) = feats[a], feats[b]
        m = [x[0] for x in bf.knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        if len(m) < 12:
            continue
        H, inl = cv2.findHomography(pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]], cv2.RANSAC, 3.0)
        if H is None:
            continue
        for src, dst, Hs in ((a, b, H), (b, a, np.linalg.inv(H))):
            qs, qd = cache[keys[src]]["quads"], cache[keys[dst]]["quads"]
            if not qs or not qd:
                continue
            h, w = shapes[dst]
            proj = cv2.perspectiveTransform(np.float32(qs).reshape(-1, 1, 2), Hs).reshape(len(qs), 4, 2)
            cen_d = np.float32([np.mean(q, 0) for q in qd])
            inside, clean = 0, []
            for i, q in enumerate(proj):
                c = q.mean(0)
                if not (0 <= c[0] < w and 0 <= c[1] < h):
                    continue
                inside += 1
                j = int(np.argmin(((cen_d - c) ** 2).sum(1)))
                iou = quad_iou(q, qd[j])
                if iou >= args.min_iou:
                    clean.append((i, j, iou))
            if inside < 10:
                continue
            share = len(clean) / inside
            stats.append(share)
            if share < args.min_clean:
                continue
            kept += 1
            for i, j, iou in clean:
                views[f"{keys[src]}|{i}"][f"{keys[dst]}|{j}"] = round(iou, 3)
    out = {k: [[kk.rsplit("|", 1)[0], int(kk.rsplit("|", 1)[1]), v] for kk, v in d.items()] for k, d in views.items()}
    json.dump(out, open(args.out, "w"))
    n_mod = sum(len(cache[k]["quads"]) for k in keys)
    nv = np.array([len(v) for v in out.values()])
    print(f"{len(pairs)} frame pairs >= {args.min_inliers} inliers; {kept} directed projections kept "
          f"(clean-landing share: median {np.median(stats):.2f})")
    print(f"modules with another view: {len(out)} of {n_mod} ({len(out) / n_mod:.0%}); views per module: "
          f"median {np.median(nv):.0f}, p90 {np.percentile(nv, 90):.0f}, max {nv.max()}")
    print("->", args.out)


if __name__ == "__main__":
    main()
