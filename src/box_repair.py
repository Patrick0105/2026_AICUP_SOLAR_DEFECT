"""Repair solar boxes that cut a module in two or hold two modules, judged against neighbouring boxes."""
from __future__ import annotations

import numpy as np

from instance_split import cells


def _frame(quads, W, H, margin=3):
    Q = [np.asarray(q, float) for q in quads]
    r = np.array([[q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()] for q in Q])
    w, h = r[:, 2] - r[:, 0], r[:, 3] - r[:, 1]
    c = (r[:, :2] + r[:, 2:]) / 2
    border = (r[:, 0] < margin) | (r[:, 1] < margin) | (r[:, 2] > W - margin) | (r[:, 3] > H - margin)
    d = np.hypot(*(c[:, None] - c[None, :]).transpose(2, 0, 1))
    near = np.argsort(d, axis=1)[:, 1:9]
    return Q, r, w, h, border, d, near


def _local(v, near, border, i):
    o = near[i]
    o = o[~border[o]] if (~border[o]).sum() >= 3 else o
    return float(np.median(v[o]))


def _outer_corners(a, b):
    u = b.mean(0) - a.mean(0)
    pa = a[np.argsort(a @ u)[:2]]
    pb = b[np.argsort(b @ u)[2:]]
    p = np.vstack([pa, pb])
    c = p.mean(0)
    return p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))].tolist()


def join_pairs(quads, dets, W, H, union=(0.75, 1.3), part=0.82, min_votes=2, min_iou=0.75):
    Q, r, w, h, border, d, near = _frame(quads, W, H)
    a = w * h
    loc = np.array([_local(a, near, border, i) for i in range(len(Q))])
    out, used = [], set()
    for i in range(len(Q)):
        if border[i] or i in used:
            continue
        for j in near[i][:6]:
            if border[j] or j in used or j == i:
                continue
            ox = max(min(r[i, 2], r[j, 2]) - max(r[i, 0], r[j, 0]), 0) / max(min(w[i], w[j]), 1e-6)
            oy = max(min(r[i, 3], r[j, 3]) - max(r[i, 1], r[j, 1]), 0) / max(min(h[i], h[j]), 1e-6)
            gx = max(r[i, 0], r[j, 0]) - min(r[i, 2], r[j, 2])
            gy = max(r[i, 1], r[j, 1]) - min(r[i, 3], r[j, 3])
            if not ((ox > 0.8 and gy < 4) or (oy > 0.8 and gx < 4)):
                continue
            x0, y0 = np.minimum(r[i, :2], r[j, :2]); x1, y1 = np.maximum(r[i, 2:], r[j, 2:])
            u = (x1 - x0) * (y1 - y0); m = (loc[i] + loc[j]) / 2
            if not (union[0] <= u / m <= union[1]) or a[i] / m > part or a[j] / m > part:
                continue
            votes = 0
            for b in dets:
                if len(b):
                    ix = np.clip(np.minimum(b[:, 2], x1) - np.maximum(b[:, 0], x0), 0, None)
                    iy = np.clip(np.minimum(b[:, 3], y1) - np.maximum(b[:, 1], y0), 0, None)
                    votes += int(((ix * iy) / ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + u - ix * iy + 1e-9) > min_iou).any())
            if votes >= min_votes:
                out.append((i, int(j), _outer_corners(Q[i], Q[j])))
                used |= {i, int(j)}
                break
    return out


def double_boxes(quads, W, H, dets=(), min_votes=0, ratio=(1.7, 2.4), tol=0.2, size=(0.6, 1.4)):
    Q, r, w, h, border, d, near = _frame(quads, W, H)
    a = w * h
    out = []
    for i in range(len(Q)):
        if border[i]:
            continue
        lw, lh = _local(w, near, border, i), _local(h, near, border, i)
        if not (ratio[0] <= a[i] / (lw * lh) <= ratio[1]):
            continue
        cut_x = abs(w[i] / 2 - lw) < tol * lw and abs(h[i] - lh) < tol * lh
        cut_y = abs(h[i] / 2 - lh) < tol * lh and abs(w[i] - lw) < tol * lw
        if cut_x == cut_y:
            continue
        votes = 0
        for b in dets:
            if len(b):
                cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
                ba = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / (lw * lh)
                inside = (cx > r[i, 0]) & (cx < r[i, 2]) & (cy > r[i, 1]) & (cy < r[i, 3])
                votes += int((inside & (ba > size[0]) & (ba < size[1])).sum() >= 2)
        if votes < min_votes:
            continue
        e = Q[i][1] - Q[i][0]
        along_u = abs(e[0]) > abs(e[1])
        nu, nv = (2, 1) if cut_x == along_u else (1, 2)
        out.append((i, cells(Q[i], nu, nv)))
    return out
