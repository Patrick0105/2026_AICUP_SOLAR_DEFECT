"""Per-frame outline size/offset calibration measured on the black fill around labels."""
from __future__ import annotations

import collections

import cv2
import numpy as np

S = np.arange(-3.0, 4.01, 0.25)


def _sides(q):
    q = np.asarray(q, float)
    c = q.mean(0)
    out = []
    for e in range(4):
        a, b = q[e], q[(e + 1) % 4]
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            out.append((np.zeros(2), None, 0.0))
            continue
        t = (b - a) / L
        n = np.array([t[1], -t[0]])
        if np.dot((a + b) / 2 - c, n) < 0:
            n = -n
        side = ("R" if n[0] > 0 else "L") if abs(n[0]) > abs(n[1]) else ("B" if n[1] > 0 else "T")
        out.append((n, side, L))
    return out


def edge_offset(img, a, b, n):
    L = np.linalg.norm(b - a)
    if L < 8:
        return None
    H, W = img.shape
    ts = np.linspace(0.15, 0.85, max(int(L * 0.7), 5))
    pts = a[None] + (b - a)[None] * ts[:, None]
    ends = np.concatenate([pts + n * S[0], pts + n * S[-1]])
    if ends[:, 0].min() < 1 or ends[:, 1].min() < 1 or ends[:, 0].max() > W - 2 or ends[:, 1].max() > H - 2:
        return None
    P = np.array([cv2.remap(img, (pts[:, 0:1] + n[0] * s).astype(np.float32), (pts[:, 1:2] + n[1] * s).astype(np.float32),
                            cv2.INTER_LINEAR)[:, 0] for s in S])
    inside = np.median(P[S <= -1.5], axis=0)
    far = P[S >= 3.0].mean(0)
    near_min = P[(S >= 0) & (S <= 2.5)].min(0)
    if np.median(far) < 30:
        kind = "outer"
    elif np.median(near_min) < 45 and np.median(far) > 60:
        kind = "line"
    else:
        return None
    pos = []
    for j in range(P.shape[1]):
        col = P[:, j]
        hi, lo = inside[j], col[S >= -0.5].min()
        if hi - lo < 40:
            continue
        half = (hi + lo) / 2
        idx = np.where((S >= -2.0) & (col <= half))[0]
        if not len(idx) or idx[0] == 0:
            continue
        i1 = idx[0]
        y0, y1, x0, x1 = col[i1 - 1], col[i1], S[i1 - 1], S[i1]
        pos.append(x0 + (half - y0) * (x1 - x0) / (y1 - y0 + 1e-6))
    return (kind, float(np.median(pos))) if len(pos) >= 3 else None


def _arrays(quads, buffer):
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    P = [Polygon(q).buffer(buffer) for q in quads]
    parent = list(range(len(P)))

    def f(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    if P:
        tree = STRtree(P)
        for a, p in enumerate(P):
            for b in tree.query(p):
                if b != a and p.intersects(P[b]):
                    parent[f(a)] = f(b)
    return [f(a) for a in range(len(P))], P


def calibrate(frames, measure, apply, kappa=0.8, min_edges=6, unit="frame", buffer=1.5, shrink_n=6.0, skip_black=False):
    recs = {}
    allv = collections.defaultdict(list)
    arrays = {}
    for k, quads in measure.items():
        img = frames[k]
        rr = []
        if unit == "array":
            arrays[k] = _arrays([np.asarray(q, float) for q in quads], buffer)
        for bi, q in enumerate(quads):
            q = np.asarray(q, float)
            for e, (n, side, L) in enumerate(_sides(q)):
                if side is None:
                    continue
                r = edge_offset(img, q[e], q[(e + 1) % 4], n)
                if r:
                    rr.append((bi, side, r[0], r[1]))
                    allv[(r[0], side)].append(r[1])
        recs[k] = rr
    gm = {key: float(np.median(v)) for key, v in allv.items()}

    def shrunk(vals):
        return 0.0 if len(vals) < 2 else kappa * min(1.0, len(vals) / min_edges) * float(np.median(vals))
    box_corr = {}
    for k, quads in apply.items():
        if k not in recs:
            continue
        res = collections.defaultdict(list)
        ares = collections.defaultdict(list)
        grp = arrays[k][0] if unit == "array" else None
        for bi, side, kind, off in recs[k]:
            x = off - gm[(kind, side)]
            res[side].append(x)
            if grp is not None:
                ares[(grp[bi], side)].append(x)
        cf = {side: shrunk(res[side]) for side in "LRTB"}
        if unit != "array":
            box_corr[k] = [cf] * len(quads)
            continue
        from shapely.geometry import Polygon
        Pm = arrays[k][1]
        lst = []
        for q in quads:
            pq = Polygon(np.asarray(q, float))
            best, ga = 0.0, None
            for j, pm in enumerate(Pm):
                if pm.intersects(pq):
                    a = pm.intersection(pq).area
                    if a > best:
                        best, ga = a, arrays[k][0][j]
            c = {}
            for side in "LRTB":
                v = ares.get((ga, side), []) if ga is not None else []
                ca = shrunk(v) if len(v) >= 2 else cf[side]
                w = len(v) / (len(v) + shrink_n)
                c[side] = w * ca + (1 - w) * cf[side]
            lst.append(c)
        box_corr[k] = lst
    wsum = {s: 0.0 for s in "LRTB"}
    nbox = 0
    for k, lst in box_corr.items():
        for c in lst:
            for s in "LRTB":
                wsum[s] += c[s]
            nbox += 1
    mean = {s: wsum[s] / max(nbox, 1) for s in "LRTB"}
    out = {}
    moved = []
    for k, quads in apply.items():
        if k not in box_corr:
            continue
        H, W = frames[k].shape
        new = []
        for q, cbox in zip(quads, box_corr[k]):
            d = {s: cbox[s] - mean[s] for s in "LRTB"}
            q = np.asarray(q, float)
            sides = _sides(q)
            shift = np.zeros_like(q)
            for e, (n, side, L) in enumerate(sides):
                if side is None:
                    continue
                a, b = q[e], q[(e + 1) % 4]
                on_border = ((a[0] <= 1 and b[0] <= 1) or (a[1] <= 1 and b[1] <= 1) or
                             (a[0] >= W - 1 and b[0] >= W - 1) or (a[1] >= H - 1 and b[1] >= H - 1))
                if on_border or (skip_black and edge_offset(frames[k], a, b, n) is not None):
                    continue
                shift[e] += d[side] * n
                shift[(e + 1) % 4] += d[side] * n
            new.append(q + shift)
            moved.append(float(np.abs(shift).max()))
        out[k] = new
    stats = {"frames": len(out), "boxes": len(moved), "median_move": float(np.median(moved)) if moved else 0.0,
             "p90_move": float(np.percentile(moved, 90)) if moved else 0.0, "edges": sum(len(v) for v in recs.values()),
             "global_medians": {f"{a}/{b}": round(v, 3) for (a, b), v in sorted(gm.items())},
             "recentred": {s: round(v, 4) for s, v in mean.items()}}
    return out, stats
