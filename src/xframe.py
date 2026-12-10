"""Cross-frame outline fusion through homographies between overlapping frames."""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def corners(q):
    a = np.array(q, float)
    c = a.mean(0)
    a = a[np.argsort(np.arctan2(a[:, 1] - c[1], a[:, 0] - c[0]))]
    return np.roll(a, -int(np.argmin(a.sum(1))), axis=0)


def align(q, ref):
    best = None
    for qq in (q, q[::-1]):
        for s in range(4):
            c = np.roll(qq, s, axis=0)
            d = float(np.square(c - ref).sum())
            if best is None or d < best[0]:
                best = (d, c)
    return best[1]


def warp(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(H).T
    return p[:, :2] / p[:, 2:3]


def touches(q, shape, m=2.0):
    return q[:, 0].min() < m or q[:, 1].min() < m or q[:, 0].max() > shape[1] - 1 - m or q[:, 1].max() > shape[0] - 1 - m


_FE = {}


def _feats(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    kp, d = cv2.ORB_create(3000).detectAndCompute(g, None)
    t = cv2.resize(g, (80, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t = (t - t.mean()) / (np.linalg.norm(t - t.mean()) + 1e-6)
    return path, np.float32([p.pt for p in kp]), d, t


def _pair(ab):
    a, b = ab
    pa, da = _FE[a][0], _FE[a][1]; pb, db = _FE[b][0], _FE[b][1]
    if da is None or db is None or len(da) < 20 or len(db) < 20:
        return a, b, None, 0
    m = [x[0] for x in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db, da, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(m) < 30:
        return a, b, None, 0
    H, inl = cv2.findHomography(pb[[x.queryIdx for x in m]], pa[[x.trainIdx for x in m]], cv2.RANSAC, 3.0)
    return a, b, (None if H is None else H.tolist()), (0 if inl is None else int(inl.sum()))


def find_pairs(groups, root, top=12, min_corr=0.3, min_inliers=60, threads=8):
    out = {}
    cv2.setNumThreads(1)
    for keys in groups:
        with ThreadPoolExecutor(threads) as P:
            for path, pts, d, t in P.map(_feats, [os.path.join(root, k) for k in keys]):
                _FE[path] = (pts, d, t)
        T = np.stack([_FE[os.path.join(root, k)][2] for k in keys]); C = T @ T.T
        cand = [(os.path.join(root, keys[i]), os.path.join(root, keys[j])) for i in range(len(keys))
                for j in np.argsort(-C[i])[1:top + 1] if C[i, j] > min_corr]
        with ThreadPoolExecutor(threads) as P:
            R = list(P.map(_pair, cand))
        for a, b, H, n in R:
            if H is not None and n >= min_inliers:
                out.setdefault(os.path.relpath(a, root), []).append([os.path.relpath(b, root), H, n])
        _FE.clear()
    return out


def fuse(boxes, want, pairs, shapes, lam=0.3, fit="global", k=2.0, max_dist=0.3):
    boxes_l = boxes
    moved = {}
    for a, nbrs in pairs.items():
        if a not in boxes_l:
            continue
        A = [(i, corners(q)) for i, q in enumerate(boxes_l[a]) if q is not None and len(q) == 4]
        A = [(i, q) for i, q in A if not touches(q, shapes[a])]
        if not A or not any(want[a][i] for i, _ in A):
            continue
        CA = np.array([q.mean(0) for _, q in A])
        size = np.array([np.linalg.norm(q - np.roll(q, 1, 0), axis=1).min() for _, q in A])
        est = {}
        for b, H, _ in nbrs:
            if b not in boxes_l:
                continue
            B = [(j, corners(q)) for j, q in enumerate(boxes_l[b]) if q is not None and len(q) == 4]
            B = [(j, q) for j, q in B if not touches(q, shapes[b])]
            if len(B) < 6:
                continue
            if not 0.1 < abs(np.linalg.det(np.asarray(H))) < 10:
                continue
            Hi = np.linalg.inv(np.asarray(H))
            CB = np.array([warp(H, q).mean(0) for _, q in B])
            m = []
            for t in range(len(A)):
                d = np.linalg.norm(CB - CA[t], axis=1); u = int(np.argmin(d))
                if d[u] < max_dist * size[t]:
                    m.append((t, u))
            if len(m) < 6:
                continue
            src = np.array([align(B[u][1], warp(Hi, A[t][1])) for t, u in m])
            dst = np.array([A[t][1] for t, _ in m])
            H2, _ = cv2.findHomography(src.reshape(-1, 2), dst.reshape(-1, 2), 0)
            if H2 is None:
                continue
            res = np.linalg.norm(warp(H2, src.reshape(-1, 2)) - dst.reshape(-1, 2), axis=1).reshape(-1, 4).mean(1)
            ok = res < 3 * np.median(res) + 0.5
            H2, _ = cv2.findHomography(src[ok].reshape(-1, 2), dst[ok].reshape(-1, 2), 0)
            if H2 is None:
                continue
            res = np.linalg.norm(warp(H2, src.reshape(-1, 2)) - dst.reshape(-1, 2), axis=1).reshape(-1, 4).mean(1)
            lim = 3 * np.median(res) + 0.5
            cen = CA[[t for t, _ in m]]
            for p, (t, u) in enumerate(m):
                i, j = A[t][0], B[u][0]
                if not want[a][i] or not want[b][j] or res[p] > min(lim, 0.15 * size[t]):
                    continue
                if fit == "global":
                    e = warp(H2, src[p])
                else:
                    d = np.linalg.norm(cen - CA[t], axis=1); d[p] = np.inf
                    near = np.argsort(d)[:8]
                    M, _ = cv2.estimateAffine2D(src[near].reshape(-1, 2), dst[near].reshape(-1, 2), method=cv2.LMEDS)
                    if M is None:
                        continue
                    e = src[p] @ M[:, :2].T + M[:, 2]
                    if np.linalg.norm(e - A[t][1], axis=1).mean() > min(lim, 0.15 * size[t]):
                        continue
                est.setdefault(t, []).append(e)
        for t, e in est.items():
            w = lam * len(e) / (len(e) + k)
            i = A[t][0]
            moved.setdefault(a, {})[i] = align((1 - w) * A[t][1] + w * np.mean(e, 0), np.asarray(boxes_l[a][i], float))
    return moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    site = json.load(open(args.sites))
    keys = sorted(json.load(open(args.cache)))
    groups = [[k for k in keys if f"/{mod}/" in k and site[os.path.basename(k)] == s] for s in ("old", "new") for mod in ("EO", "IR")]
    pairs = find_pairs(groups, args.test_root)
    json.dump(pairs, open(args.out, "w"))
    n = [len(v) for v in pairs.values()]
    print(f"{sum(n)} frame pairs, {len(n)} frames with a neighbour (median {int(np.median(n))}) -> {args.out}")


if __name__ == "__main__":
    main()
