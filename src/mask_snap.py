"""Refit panel quadrilaterals to the non-black area of the frame."""
from __future__ import annotations

import cv2
import numpy as np


def non_black(bgr, thr=15):
    return (bgr.max(axis=2) > thr).astype(np.uint8)


def snap_quads(bgr, quads, thr=15, grow=6, min_keep=0.5, min_black=0.0):
    if not quads:
        return []
    h, w = bgr.shape[:2]
    m = non_black(bgr, thr)
    masks = []
    for q in quads:
        qm = np.zeros((h, w), np.uint8)
        cv2.fillPoly(qm, [np.round(np.asarray(q, np.float32)).astype(np.int32)], 1)
        masks.append(qm)
    claimed = np.zeros((h, w), np.int32)
    for qm in masks:
        claimed += qm
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * grow + 1, 2 * grow + 1))
    out = []
    for q, qm in zip(quads, masks):
        own = qm.astype(bool) & (m > 0)
        others = (claimed - qm) > 0
        grown = (cv2.dilate(qm, k) > 0) & (m > 0) & ~others
        region = own | grown
        area_q = qm.sum()
        if area_q == 0 or own.sum() < min_keep * area_q:
            out.append(q)
            continue
        if grow == 0 and area_q - own.sum() < min_black * area_q:
            out.append(q)
            continue
        ys, xs = np.nonzero(region)
        box = cv2.boxPoints(cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32)))
        out.append([[round(float(x), 2), round(float(y), 2)] for x, y in box])
    return out
