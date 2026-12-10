"""Fit four straight edges to an instance mask."""
from __future__ import annotations

import cv2
import numpy as np


def fit_quad_lines(sub, rect, trim=0.2, max_move=0.2):
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    box = cv2.boxPoints(rect).astype(np.float64)
    short = max(min(rect[1]), 1e-6)
    d = np.zeros((len(c), 4))
    t = np.zeros((len(c), 4))
    for i in range(4):
        a, b = box[i], box[(i + 1) % 4]
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            return None
        u = (b - a) / L
        t[:, i] = (c - a) @ u / L
        d[:, i] = np.abs((c - a) @ np.array([-u[1], u[0]]))
    side = d.argmin(1)
    lines = []
    for i in range(4):
        m = (side == i) & (t[:, i] > trim) & (t[:, i] < 1 - trim)
        if m.sum() < 4:
            return None
        vx, vy, px, py = cv2.fitLine(c[m].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([px, py], np.float64), np.array([vx, vy], np.float64)))
    out = []
    for i in range(4):
        (p1, v1), (p2, v2) = lines[i - 1], lines[i]
        den = v1[0] * v2[1] - v1[1] * v2[0]
        if abs(den) < 1e-6:
            return None
        s_ = ((p2[0] - p1[0]) * v2[1] - (p2[1] - p1[1]) * v2[0]) / den
        q = p1 + s_ * v1
        if np.linalg.norm(q - box[i]) > max_move * short:
            return None
        out.append(q)
    return np.array(out)
