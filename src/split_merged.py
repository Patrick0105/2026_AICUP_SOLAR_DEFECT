"""Split quadrilaterals that swallowed two or three neighbouring panels."""
from __future__ import annotations

import cv2
import numpy as np


def _rect(q):
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.asarray(q, np.float32))
    return cx, cy, w, h, ang


def split_merged(quads, ratio=1.6, max_parts=3):
    if len(quads) < 3:
        return [(i, q) for i, q in enumerate(quads)]
    rects = [_rect(q) for q in quads]
    area = np.array([r[2] * r[3] for r in rects])
    med = np.median(area)
    normal = [r for r, a in zip(rects, area) if 0.6 * med <= a <= 1.4 * med]
    if not normal:
        return [(i, q) for i, q in enumerate(quads)]
    s = float(np.median([min(r[2], r[3]) for r in normal]))
    l = float(np.median([max(r[2], r[3]) for r in normal]))
    out = []
    for i, (q, r, a) in enumerate(zip(quads, rects, area)):
        if a <= ratio * med:
            out.append((i, q))
            continue
        cx, cy, w, h, ang = r
        best = None
        for k in range(2, max_parts + 1):
            for axis in ("w", "h"):
                pw, ph = (w / k, h) if axis == "w" else (w, h / k)
                err = min(abs(np.log(min(pw, ph) / s)) + abs(np.log(max(pw, ph) / l)), 9.0)
                if best is None or err < best[0]:
                    best = (err, k, axis)
        _, k, axis = best
        t = np.deg2rad(ang)
        ux, uy = np.cos(t), np.sin(t)
        vx, vy = -np.sin(t), np.cos(t)
        for j in range(k):
            off = (j + 0.5) / k - 0.5
            if axis == "w":
                px, py, pw, ph = cx + off * w * ux, cy + off * w * uy, w / k, h
            else:
                px, py, pw, ph = cx + off * h * vx, cy + off * h * vy, w, h / k
            box = cv2.boxPoints(((px, py), (pw, ph), ang))
            out.append((i, [[round(float(x), 2), round(float(y), 2)] for x, y in box]))
    return out
