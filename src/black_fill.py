"""Add boxes for bright regions that no box covers (the organisers paint everything outside labels black)."""
from __future__ import annotations

import cv2
import numpy as np

BLACK = 20


def rects(quads):
    out = []
    for q in quads:
        if q is None or len(q) == 0:
            continue
        p = np.asarray(q["points"] if isinstance(q, dict) else q, float)
        if len(p):
            out.append((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
    return out


def free_regions(lum, quads, margin=3, min_area=300, min_side=8, min_fill=0.75):
    H, W = lum.shape
    bright = (lum > BLACK).astype(np.uint8)
    cover = np.zeros((H, W), np.uint8)
    for q in quads:
        cv2.fillPoly(cover, [np.int32(np.round(np.asarray(q)))], 1)
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    free = cv2.bitwise_and(bright, 1 - cv2.dilate(cover, grow))
    free = cv2.morphologyEx(free, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(free, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < min_area:
            continue
        m = lab == i
        pts = np.column_stack(np.nonzero(m)[::-1]).astype(np.float32)
        (_, (rw, rh), _) = cv2.minAreaRect(pts)
        if min(rw, rh) + 1 < min_side or a / max((rw + 1) * (rh + 1), 1) < min_fill:
            continue
        out.append(((int(x), int(y), int(x + w), int(y + h)), m))
    return out


def _grow_to_paint(lum, mask, margin):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 3, 2 * margin + 3))
    return cv2.bitwise_and(cv2.dilate(mask.astype(np.uint8), k), (lum > BLACK).astype(np.uint8)) > 0


def _rect(m):
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _cut(rect, dets, size):
    x0, y0, x1, y1 = rect
    long_x = x1 - x0 >= y1 - y0
    a, b = (x0, x1) if long_x else (y0, y1)
    n = max(int(round((b - a) / size)), 1) if size else 1
    if len(dets):
        c = np.sort(np.concatenate([dets[:, 0], dets[:, 2]]) if long_x else np.concatenate([dets[:, 1], dets[:, 3]]))
        c = c[(c > a + 0.3 * (size or 1e9)) & (c < b - 0.3 * (size or 1e9))]
        groups = np.split(c, np.nonzero(np.diff(c) > 0.3 * max(size or 0, 8))[0] + 1) if len(c) else []
        cuts = [float(np.median(g)) for g in groups]
        if cuts:
            return [a, *cuts, b], long_x
    return list(np.linspace(a, b, n + 1)), long_x


def fill_boxes(lum, quads, dets, size=None, **kw):
    H, W = lum.shape
    dets = np.asarray(dets, float).reshape(-1, 4)
    new = []
    for rect, mask in free_regions(lum, quads, **kw):
        whole = _grow_to_paint(lum, mask, 3)
        x0, y0, x1, y1 = _rect(whole)
        keep = (dets[:, 2] > x0) & (dets[:, 0] < x1) & (dets[:, 3] > y0) & (dets[:, 1] < y1)
        lx = x1 - x0 >= y1 - y0
        cuts, long_x = _cut((x0, y0, x1, y1), dets[keep], size(lx) if size else None)
        for a, b in zip(cuts[:-1], cuts[1:]):
            s, e = int(round(a)), int(round(b))
            part = whole[:, s:e] if long_x else whole[s:e, :]
            if part.sum() < 100:
                continue
            u0, v0, u1, v1 = _rect(part)
            bx0, by0, bx1, by1 = (s + u0, v0, s + u1, v1) if long_x else (u0, s + v0, u1, s + v1)
            bx0, by0, bx1, by1 = float(bx0), float(by0), float(min(bx1, W)), float(min(by1, H))
            new.append([[bx1, by0], [bx0, by0], [bx0, by1], [bx1, by1]])
    return new
