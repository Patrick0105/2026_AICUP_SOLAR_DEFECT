"""Old-site hotspot decisions per physical module instead of per view."""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg


def order(q):
    q = np.array(q, np.float32)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q[:, 0] + q[:, 1])), axis=0)


def crop(img, pts, size=(40, 64)):
    pts = np.array(pts, np.float32)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts))
    q = order(pts)
    if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[3] - q[0]):
        q = np.roll(q, -1, axis=0)
    w, h = size
    m = cv2.getPerspectiveTransform(q, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32))
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_AREA).astype(np.float32)


def unit(c):
    v = c.ravel() - c.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def area(pts):
    p = np.array(pts, float)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default="outputs/ir/hot_cls_test.json")
    ap.add_argument("--views", default="outputs/ir/module_views_old.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--min-p", type=float, default=0.47, help="the cls_add threshold")
    ap.add_argument("--floor", type=float, default=0.05, help="views below this never carry information")
    ap.add_argument("--ncc", type=float, default=0.8)
    ap.add_argument("--view-score", type=float, default=0.5)
    ap.add_argument("--min-area", type=float, default=2500.0)
    ap.add_argument("--size-tol", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    probs = json.load(open(a.probs))["frames"]
    site = json.load(open(a.sites))
    cand = []
    for k in sorted(probs):
        if site[os.path.basename(k)] != "old":
            continue
        img = None
        for i, o in enumerate(probs[k]):
            if o["p"] < a.floor:
                continue
            if img is None:
                img = cv2.imread(os.path.join(a.test_root, k), cv2.IMREAD_GRAYSCALE)
            c = crop(img, o["points"])
            cand.append({"k": k, "i": i, "p": float(o["p"]), "area": area(o["points"]),
                         "v": (unit(c), unit(c[::-1, ::-1]))})
    n = len(cand)
    pos = {(c["k"], c["i"]): j for j, c in enumerate(cand)}
    v0 = np.stack([c["v"][0] for c in cand])
    v1 = np.stack([c["v"][1] for c in cand])
    ncc = np.maximum(v0 @ v0.T, v0 @ v1.T)
    ar = np.array([c["area"] for c in cand])
    ratio = np.minimum.outer(ar, ar) / np.maximum.outer(ar, ar)
    big = np.minimum.outer(ar, ar) >= a.min_area
    link = (ncc >= a.ncc) & big & (ratio >= (1 - a.size_tol) ** 2)
    n_app = int(np.triu(link, 1).sum())
    n_geo = 0
    for key, lst in json.load(open(a.views)).items():
        k, i = key.rsplit("|", 1)
        j = pos.get((k, int(i)))
        if j is None:
            continue
        for k2, i2, s in lst:
            j2 = pos.get((k2, int(i2)))
            if j2 is not None and s >= a.view_score and not link[j, j2]:
                link[j, j2] = link[j2, j] = True
                n_geo += 1
    link |= link.T
    np.fill_diagonal(link, False)
    _, lab = cg.connected_components(sp.csr_matrix(link), directed=False)
    p = np.array([c["p"] for c in cand])
    groups, drop = [], []
    for g in np.unique(lab):
        idx = np.where(lab == g)[0]
        pp = p[idx]
        flagged = [int(j) for j in idx if p[j] >= a.min_p]
        if not flagged:
            continue
        mean = float(pp.mean())
        out = mean < a.min_p
        groups.append({"views": int(len(idx)), "flagged": len(flagged), "below": int(len(idx) - len(flagged)),
                       "mean_p": round(mean, 4), "min_p": round(float(pp.min()), 4), "max_p": round(float(pp.max()), 4),
                       "dropped": out, "frames": sorted(os.path.basename(cand[j]["k"]) for j in idx)})
        if out:
            drop += [[cand[j]["k"], cand[j]["i"]] for j in flagged]
    groups.sort(key=lambda g: (-g["views"], g["frames"]))
    drop.sort()
    json.dump({"_how": f"python src/old_hot_groups.py (min_p {a.min_p}, floor {a.floor}, ncc {a.ncc}, min_area {a.min_area}, "
                       f"size_tol {a.size_tol}, view_score {a.view_score})",
               "candidates": n, "links": {"appearance": n_app, "geometric_extra": n_geo},
               "groups": groups, "drop": drop}, open(a.out, "w"), indent=1)
    kept = sum(g["flagged"] for g in groups if not g["dropped"])
    print(f"{n} old-site candidates (p >= {a.floor}), {sum(g['flagged'] for g in groups)} flagged in {len(groups)} physical modules; "
          f"{len(drop)} flagged views of {sum(g['dropped'] for g in groups)} modules dropped (mean p < {a.min_p}), {kept} kept -> {a.out}")
    for g in groups:
        if g["views"] > 1:
            print(f"  views {g['views']:3d}  flagged {g['flagged']:2d}  below {g['below']:2d}  p {g['min_p']:.3f}-{g['max_p']:.3f} "
                  f"mean {g['mean_p']:.3f}  {'DROP' if g['dropped'] else 'keep'}  {' '.join(f[5:8] for f in g['frames'][:12])}")


if __name__ == "__main__":
    main()
