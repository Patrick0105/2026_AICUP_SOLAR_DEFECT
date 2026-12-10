"""Outline the hot area inside a predicted hotspot panel."""
from __future__ import annotations

import cv2
import numpy as np


def hot_blob(gray, quad, k_mad=3.0, min_delta=25.0, min_frac=0.01, max_frac=0.7, pad=1.0):
    q = np.asarray(quad, np.float32)
    x0, y0 = np.floor(q.min(0)).astype(int)
    x1, y1 = np.ceil(q.max(0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, gray.shape[1]), min(y1, gray.shape[0])
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = gray[y0:y1, x0:x1].astype(np.float32)
    mask = np.zeros(crop.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(q - [x0, y0]).astype(np.int32)], 1)
    px = crop[mask > 0]
    if px.size < 20:
        return None
    med = float(np.median(px))
    mad = float(np.median(np.abs(px - med))) + 1e-6
    thr = med + max(min_delta, k_mad * 1.4826 * mad)
    hot = ((crop >= thr) & (mask > 0)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = stats[i, cv2.CC_STAT_AREA]
    frac = area / float(mask.sum())
    if not (min_frac <= frac <= max_frac):
        return None
    ys, xs = np.nonzero(lab == i)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    box = cv2.boxPoints(((cx, cy), (w + 2 * pad, h + 2 * pad), ang)) + [x0, y0]
    return [[round(float(x), 2), round(float(y), 2)] for x, y in box]


def _order_tall(quad):
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(quad, np.float32)))
    s = box.sum(1); d = np.diff(box, axis=1).ravel()
    tl, br, tr, bl = box[np.argmin(s)], box[np.argmax(s)], box[np.argmin(d)], box[np.argmax(d)]
    src = np.array([tl, tr, br, bl], np.float32)
    if np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl):
        src = np.array([tr, br, bl, tl], np.float32)
    return src


def hot_region(gray, quad, W=60, H=96, margin=3, min_contrast=15.0, min_frac=0.08, max_frac=0.85):
    src = _order_tall(quad)
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    r = cv2.warpPerspective(gray, M, (W, H)).astype(np.uint8)
    r = cv2.GaussianBlur(r, (3, 3), 0)
    inner = r[margin:H - margin, margin:W - margin]
    t, _ = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hot = (inner > t).astype(np.uint8)
    hot = cv2.morphologyEx(hot, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = lab == i
    frac = comp.sum() / float(inner.size)
    contrast = float(inner[comp].mean() - inner[~comp].mean())
    if not (min_frac <= frac <= max_frac) or contrast < min_contrast:
        return None
    x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    rect = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32) + margin
    back = cv2.perspectiveTransform(rect[None], np.linalg.inv(M))[0]
    return [[round(float(px), 2), round(float(py), 2)] for px, py in back]


def sat_dot_contrast(gray, quad, sat=245, ring=3, max_frac=0.08, W=40, H=64, border=2, return_pos=False,
                     return_shape=False):
    src = _order_tall(quad)
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    r = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(src, dst), (W, H), flags=cv2.INTER_LINEAR)
    inner = np.zeros_like(r, np.uint8)
    inner[border:-border, border:-border] = 1
    n, lab, stats, cen = cv2.connectedComponentsWithStats(((r >= sat) & (inner > 0)).astype(np.uint8), 8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1, 2 * ring + 1))
    best = None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area / float(W * H) > max_frac:
            continue
        comp = (lab == i).astype(np.uint8)
        rg = (cv2.dilate(comp, k) > 0) & (comp == 0) & (inner > 0)
        if rg.sum() < 5:
            continue
        c = float(255 - np.median(r[rg]))
        if best is None or c * np.sqrt(area) > best[0]:
            elong = stats[i, cv2.CC_STAT_HEIGHT] / float(stats[i, cv2.CC_STAT_WIDTH])
            best = (c * np.sqrt(area), c, float(cen[i][0] / W), float(cen[i][1] / H), elong)
    if best is None:
        return (None, None, None, None) if return_shape else (None, None, None) if return_pos else None
    if return_shape:
        return best[1:]
    return best[1:4] if return_pos else best[1]


def blob_contrast(gray, quad, **kw):
    b = hot_blob(gray, quad, **kw)
    if b is None:
        return None
    q = np.asarray(quad, np.float32)
    m = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
    mb = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mb, [np.round(np.asarray(b, np.float32)).astype(np.int32)], 1)
    px, pb = gray[m > 0], gray[(mb > 0) & (m > 0)]
    if not px.size or not pb.size:
        return None
    return float(np.percentile(pb, 90) - np.median(px))
