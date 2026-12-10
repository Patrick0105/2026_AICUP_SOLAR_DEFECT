"""TIoU-based F1 for one class, following the organisers' evaluation definition."""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union


def poly(pts):
    p = Polygon(pts)
    return p if p.is_valid else p.buffer(0)


def frame_terms(gts, preds):
    if not gts or not preds:
        return 0.0, 0.0
    G, P = np.array(gts, dtype=object), np.array(preds, dtype=object)
    gb, pb = shapely.bounds(G), shapely.bounds(P)
    cand = ((gb[:, None, 0] < pb[None, :, 2]) & (pb[None, :, 0] < gb[:, None, 2]) &
            (gb[:, None, 1] < pb[None, :, 3]) & (pb[None, :, 1] < gb[:, None, 3]))
    gi, pj = np.nonzero(cand)
    inter = np.zeros(cand.shape)
    if len(gi):
        inter[gi, pj] = shapely.area(shapely.intersection(G[gi], P[pj]))
    ga, pa = shapely.area(G), shapely.area(P)
    r_sum = 0.0
    for i in range(len(G)):
        j = int(np.argmax(inter[i]))
        a = inter[i, j]
        if a > 0:
            r_sum += a / (ga[i] + pa[j] - a) * a / ga[i]
    best = {}
    for j in range(len(P)):
        i = int(np.argmax(inter[:, j]))
        a = inter[i, j]
        if a <= 0 or pa[j] <= 0:
            continue
        iou = a / (ga[i] + pa[j] - a)
        others = [G[k] for k in np.nonzero(inter[:, j] > 0)[0] if k != i]
        o = 0.0
        if others:
            spill = P[j].intersection(unary_union(others))
            o = max(0.0, spill.area - spill.intersection(G[i]).area) / pa[j]
        s = iou * (1 - o)
        if s > best.get(i, -1.0):
            best[i] = s
    return r_sum, float(sum(best.values()))


def f1(frames):
    r = s = 0.0
    n_g = n_p = 0
    for gts, preds in frames:
        a, b = frame_terms(gts, preds)
        r += a; s += b; n_g += len(gts); n_p += len(preds)
    R, P = r / max(n_g, 1), s / max(n_p, 1)
    return {"F1": 2 * P * R / (P + R) if P + R else 0.0, "P": P, "R": R, "n_gt": n_g, "n_pred": n_p}


def scale_quad(q, f):
    q = np.float64(q)
    c = q.mean(0)
    return (c + (q - c) * f).tolist()


def align(q, ref):
    q, ref = np.float64(q), np.float64(ref)
    best = None
    for qq in (q, q[::-1]):
        for s in range(len(qq)):
            c = np.roll(qq, s, axis=0)
            d = float(np.square(c - ref).sum())
            if best is None or d < best[0]:
                best = (d, c)
    return best[1]


def match_outlines(base, other, min_iou=0.7, mode="swap"):
    out = [None] * len(base)
    if not base or not other:
        return out
    B = np.array([poly(q) for q in base], dtype=object)
    O = np.array([poly(q) for q in other], dtype=object)
    bb, ob = shapely.bounds(B), shapely.bounds(O)
    for i in range(len(B)):
        cand = np.nonzero((bb[i, 0] < ob[:, 2]) & (ob[:, 0] < bb[i, 2]) & (bb[i, 1] < ob[:, 3]) & (ob[:, 1] < bb[i, 3]))[0]
        if not len(cand):
            continue
        a = shapely.area(shapely.intersection(B[i], O[cand]))
        iou = a / (B[i].area + shapely.area(O[cand]) - a)
        k = int(np.argmax(iou))
        if iou[k] >= min_iou:
            q = other[cand[k]]
            out[i] = q if mode == "swap" else ((np.float64(base[i]) + align(q, base[i])) / 2).tolist()
    return out
