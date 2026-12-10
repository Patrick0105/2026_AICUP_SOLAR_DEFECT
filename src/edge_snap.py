"""Refit outer box edges against the organisers' black background, edge by edge."""
from __future__ import annotations

import cv2
import numpy as np


def _bilinear(img, xs, ys):
    h, w = img.shape
    xs = np.clip(xs, 0, w - 1.001); ys = np.clip(ys, 0, h - 1.001)
    x0 = np.floor(xs).astype(int); y0 = np.floor(ys).astype(int)
    fx, fy = xs - x0, ys - y0
    return ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1] +
            (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])


def edge_shifts(lum, quad, black=12.0, n_samples=11, reach=3.0, step=0.1, min_outer=0.8):
    q = np.asarray(quad, float); c = q.mean(0); m = len(q)
    d = np.arange(-reach, reach + 1e-9, step)
    out = []
    for k in range(m):
        p0, p1 = q[k], q[(k + 1) % m]
        e = p1 - p0; L = np.hypot(*e)
        if L < 4:
            out.append(None); continue
        nrm = np.array([e[1], -e[0]]) / L
        if np.dot((p0 + p1) / 2 - c, nrm) < 0:
            nrm = -nrm
        ts = np.linspace(0.15, 0.85, n_samples)
        pts = p0[None] + ts[:, None] * e[None]
        band = np.stack([_bilinear(lum, pts[:, 0] + s * nrm[0], pts[:, 1] + s * nrm[1]) for s in (2.0, 2.5, 3.0)], 1)
        if (band.max(1) < black).mean() < min_outer:
            out.append(None); continue
        cross = []
        for p in pts:
            prof = _bilinear(lum, p[0] + d * nrm[0], p[1] + d * nrm[1])
            inside = np.median(prof[d <= -1.5])
            if inside < 3 * black:
                continue
            half = inside / 2
            above = np.nonzero(prof >= half)[0]
            if len(above) == 0 or above[-1] + 1 >= len(d):
                continue
            i = above[-1]
            a, b = prof[i], prof[i + 1]
            cross.append(d[i] + step * (a - half) / max(a - b, 1e-6))
        out.append(float(np.median(cross)) if len(cross) >= max(3, n_samples // 3) else None)
    return out


def gap_shifts(lum, quad, black=12.0, n_samples=11, reach=2.5, step=0.1, min_dip=0.15):
    q = np.asarray(quad, float); c = q.mean(0); m = len(q)
    d = np.arange(-reach, reach + 1e-9, step)
    out = []
    for k in range(m):
        p0, p1 = q[k], q[(k + 1) % m]
        e = p1 - p0; L = np.hypot(*e)
        if L < 4:
            out.append(None); continue
        nrm = np.array([e[1], -e[0]]) / L
        if np.dot((p0 + p1) / 2 - c, nrm) < 0:
            nrm = -nrm
        pts = p0[None] + np.linspace(0.15, 0.85, n_samples)[:, None] * e[None]
        band = np.stack([_bilinear(lum, pts[:, 0] + s * nrm[0], pts[:, 1] + s * nrm[1]) for s in (2.0, 2.5, 3.0)], 1)
        if (band.max(1) < black).mean() >= 0.5:
            out.append(None); continue
        mins = []
        for p in pts:
            prof = _bilinear(lum, p[0] + d * nrm[0], p[1] + d * nrm[1])
            i = int(np.argmin(prof))
            ends = (np.median(prof[:5]) + np.median(prof[-5:])) / 2
            if i == 0 or i == len(d) - 1 or ends <= 0 or (ends - prof[i]) / ends < min_dip:
                continue
            a, b, cc = prof[i - 1], prof[i], prof[i + 1]
            den = a - 2 * b + cc
            mins.append(d[i] + (0.5 * step * (a - cc) / den if den > 1e-6 else 0.0))
        out.append(float(np.median(mins)) if len(mins) >= max(3, n_samples // 3) else None)
    return out


def edge_sides(quad):
    q = np.asarray(quad, float); c = q.mean(0); out = []
    for k in range(len(q)):
        mid = (q[k] + q[(k + 1) % len(q)]) / 2 - c
        out.append(("L" if mid[0] < 0 else "R") if abs(mid[0]) > abs(mid[1]) else ("T" if mid[1] < 0 else "B"))
    return out


def move_edges(quad, shifts):
    q = np.asarray(quad, float); c = q.mean(0); m = len(q)
    lines = []
    for k in range(m):
        p0, p1 = q[k], q[(k + 1) % m]
        e = p1 - p0; L = np.hypot(*e) + 1e-9
        nrm = np.array([e[1], -e[0]]) / L
        if np.dot((p0 + p1) / 2 - c, nrm) < 0:
            nrm = -nrm
        lines.append((p0 + (shifts[k] or 0.0) * nrm, e / L))
    new = []
    for k in range(m):
        (a, u), (b, v) = lines[(k - 1) % m], lines[k]
        A = np.array([u, -v]).T
        if abs(np.linalg.det(A)) < 1e-9:
            new.append(q[k]); continue
        t = np.linalg.solve(A, b - a)
        new.append(a + t[0] * u)
    return np.array(new)


def edge_profile(lum, quad, k, black=12.0, n_samples=29, reach=3.0, step=0.1):
    q = np.asarray(quad, float); c = q.mean(0); m = len(q)
    p0, p1 = q[k], q[(k + 1) % m]
    e = p1 - p0; L = np.hypot(*e)
    nrm = np.array([e[1], -e[0]]) / max(L, 1e-9)
    if np.dot((p0 + p1) / 2 - c, nrm) < 0:
        nrm = -nrm
    d = np.arange(-reach, reach + 1e-9, step)
    ts = np.linspace(0.08, 0.92, n_samples)
    T, S = [], []
    for t in ts:
        p = p0 + t * e
        band = _bilinear(lum, p[0] + np.array([2.0, 2.5, 3.0]) * nrm[0], p[1] + np.array([2.0, 2.5, 3.0]) * nrm[1])
        if band.max() >= black:
            continue
        prof = _bilinear(lum, p[0] + d * nrm[0], p[1] + d * nrm[1])
        inside = np.median(prof[d <= -1.5])
        if inside < 3 * black:
            continue
        above = np.nonzero(prof >= inside / 2)[0]
        if len(above) == 0 or above[-1] + 1 >= len(d):
            continue
        i = above[-1]
        a, b = prof[i], prof[i + 1]
        T.append(t); S.append(d[i] + step * (a - inside / 2) / max(a - b, 1e-6))
    return np.array(T), np.array(S), nrm


def arrays(lum, quads, black=20):
    n, lab = cv2.connectedComponents((lum > black).astype(np.uint8), connectivity=8)
    H, W = lum.shape
    groups = {}
    for i, q in enumerate(quads):
        cx, cy = np.asarray(q, float).mean(0)
        groups.setdefault(int(lab[int(np.clip(cy, 0, H - 1)), int(np.clip(cx, 0, W - 1))]), []).append(i)
    return list(groups.values())


def frame_slant(lum, quads, min_edges=(6, 4), flat=0.002, **kw):
    up, across = [], []
    for quad in quads:
        q = np.asarray(quad, float)
        sides = edge_sides(q)
        for k, sd in enumerate(sides):
            e = q[(k + 1) % 4] - q[k]
            L = np.hypot(*e)
            if L < 30:
                continue
            t, s, _ = edge_profile(lum, q, k, **kw)
            if len(t) < 15:
                continue
            keep = np.abs(s - np.median(s)) < 1.5
            if keep.sum() < 10:
                continue
            slope = np.polyfit(t[keep], s[keep], 1)[0] / L
            if sd in "LR":
                up.append(np.sign(e[1]) * slope * (1 if sd == "R" else -1))
            else:
                across.append(np.sign(e[0]) * slope * (1 if sd == "B" else -1))
    a = float(np.median(up)) if len(up) >= min_edges[0] else None
    b = float(np.median(across)) if len(across) >= min_edges[1] else None
    return tuple(v if v is None or abs(v) >= flat else 0.0 for v in (a, b))


def slant_quad(quad, a, b):
    q = np.asarray(quad, float); c = q.mean(0)
    return np.stack([q[:, 0] + a * (q[:, 1] - c[1]), q[:, 1] + b * (q[:, 0] - c[0])], 1).tolist()


def tilt_quad(lum, quad, alpha=1.0, min_cover=0.5, max_slope=4.0, **kw):
    q = np.asarray(quad, float); m = len(q)
    if m != 4:
        return quad
    c = q.mean(0); lines = []; moved = False
    for k in range(m):
        p0, p1 = q[k], q[(k + 1) % m]
        L = np.hypot(*(p1 - p0))
        a, b = p0, p1
        if L >= 20:
            t, s, nrm = edge_profile(lum, q, k, **kw)
            if len(t) >= max(8, min_cover * 29):
                keep = np.abs(s - np.median(s)) < 1.5
                if keep.sum() >= 8 and np.ptp(t[keep]) > 0.4:
                    slope = np.polyfit(t[keep], s[keep], 1)[0]
                    if abs(slope) <= max_slope:
                        a = p0 - alpha * slope / 2 * nrm; b = p1 + alpha * slope / 2 * nrm; moved = True
        lines.append((a, b - a))
    if not moved:
        return quad
    new = []
    for k in range(m):
        (a, u), (b, v) = lines[(k - 1) % m], lines[k]
        A = np.array([u, -v]).T
        new.append(q[k] if abs(np.linalg.det(A)) < 1e-9 else a + np.linalg.solve(A, b - a)[0] * u)
    return np.array(new).tolist()


def frame_snap(quad, lum, t=3.0, bright=15.0):
    q = np.array(quad, float); H, W = lum.shape; c = q.mean(0); moved = False
    x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
    a, b = int(max(y0 + 2, 0)), int(min(y1 - 2, H)); e, f = int(max(x0 + 2, 0)), int(min(x1 - 2, W))

    def is_bright(s):
        return s.size > 0 and s.mean() > bright

    if 0 < x0 < t and is_bright(lum[a:b, 0:max(int(np.ceil(x0)), 1)]):
        q[q[:, 0] < c[0], 0] -= x0; moved = True
    if 0 < W - x1 < t and is_bright(lum[a:b, min(int(x1), W - 1):W]):
        q[q[:, 0] > c[0], 0] += W - x1; moved = True
    if 0 < y0 < t and is_bright(lum[0:max(int(np.ceil(y0)), 1), e:f]):
        q[q[:, 1] < c[1], 1] -= y0; moved = True
    if 0 < H - y1 < t and is_bright(lum[min(int(y1), H - 1):H, e:f]):
        q[q[:, 1] > c[1], 1] += H - y1; moved = True
    return q, moved


def refine_quads(bgr, quads, offset=0.0, alpha=1.0, max_shift=2.0, lum=None, deadband=0.0, **kw):
    if lum is None:
        lum = bgr.max(axis=2).astype(np.float32)
    out = []
    for q in quads:
        if q is None or len(q) != 4:
            out.append(q); continue
        sh = edge_shifts(lum, q, **kw)
        offs = [offset.get(sd, 0.0) for sd in edge_sides(q)] if isinstance(offset, dict) else [offset] * len(sh)
        sh = [None if s is None or abs(s + o) > max_shift or abs(s + o) < deadband else alpha * (s + o) for s, o in zip(sh, offs)]
        out.append(move_edges(q, sh).tolist() if any(s is not None for s in sh) else q)
    return out
