"""Align module boxes of one frame to shared row/column lines."""
from __future__ import annotations

import numpy as np


def corners(q):
    if q is None or len(q) != 4:
        return None
    a = np.array(q, float)
    c = a.mean(0)
    a = a[np.argsort(np.arctan2(a[:, 1] - c[1], a[:, 0] - c[0]))]
    return np.roll(a, -int(np.argmin(a.sum(1))), axis=0)


def _next_box(C, i, a, b, c, d, max_gap, max_side):
    me = (C[i, a] + C[i, b]) / 2
    side = C[i, b] - C[i, a]
    L = np.linalg.norm(side)
    if L < 1e-6:
        return None
    u = side / L
    v = np.array([u[1], -u[0]])
    if np.dot(v, me - C[i].mean(0)) < 0:
        v = -v
    depth = 2 * np.dot(v, me - C[i].mean(0))
    best, bd = None, 1e18
    other = (C[:, c] + C[:, d]) / 2
    side_o = np.linalg.norm(C[:, d] - C[:, c], axis=1)
    for j in np.nonzero(np.abs(side_o - L) < max_side * L)[0]:
        if j == i:
            continue
        w = other[j] - me
        along, across = np.dot(w, v), np.dot(w, u)
        if abs(along) < max_gap * depth and abs(across) < max_side * L and abs(along) + abs(across) < bd:
            best, bd = int(j), abs(along) + abs(across)
    return best


def chains(C, a, b, c, d, max_gap=.35, max_side=.3):
    n = len(C)
    nxt = [_next_box(C, i, a, b, c, d, max_gap, max_side) for i in range(n)]
    back = [_next_box(C, i, c, d, a, b, max_gap, max_side) for i in range(n)]
    linked = [None] * n
    has_prev = [False] * n
    for i, j in enumerate(nxt):
        if j is not None and back[j] == i and not has_prev[j]:
            linked[i] = j
            has_prev[j] = True
    out = []
    for i in range(n):
        if not has_prev[i]:
            ch, j = [i], linked[i]
            while j is not None and len(ch) <= n:
                ch.append(j)
                j = linked[j]
            out.append(ch)
    return out


def _local_fit(t, y, at, window_t):
    keep = np.abs(t - at) <= window_t
    for _ in range(2):
        if keep.sum() < 3 or np.ptp(t[keep]) < 1e-6:
            return None
        p = np.polyfit(t[keep], y[keep], 1)
        r = y - np.polyval(p, t)
        s = 1.4826 * np.median(np.abs(r[keep])) + 1e-6
        keep = (np.abs(t - at) <= window_t) & (np.abs(r) <= 3 * s)
    if keep.sum() < 3:
        return None
    return float(np.polyval(np.polyfit(t[keep], y[keep], 1), at))


def _fit_lines(C, D, ch, idx, axis, window, min_len):
    if len(ch) < min_len:
        return
    other = 1 - axis
    t = C[ch][:, idx, axis].ravel()
    y = C[ch][:, idx, other].ravel()
    pitch = np.median(np.abs(np.diff(C[ch].mean(1)[:, axis]))) + 1e-6
    for b in ch:
        for k in idx:
            f = _local_fit(t, y, C[b, k, axis], (window + .5) * pitch)
            if f is not None:
                D[b, k, other] += f - C[b, k, other]


def _fit_pitch(C, D, ch, pairs, axis, window, min_len):
    if len(ch) < min_len:
        return
    pos = np.arange(len(ch), dtype=float)
    for k in pairs:
        y = C[ch][:, k, axis]
        for i, b in enumerate(ch):
            f = _local_fit(pos, y, pos[i], window + .5)
            if f is not None:
                D[b, k, axis] += f - y[i]


def fit_frame(quads, alpha=.5, window=4, min_len=4, pitch=0., pitch_window=3):
    idx, C = [], []
    for i, q in enumerate(quads):
        c = corners(q)
        if c is not None:
            idx.append(i)
            C.append(c)
    out = [None if q is None else [list(map(float, p)) for p in q] for q in quads]
    if len(C) < min_len:
        return out
    C = np.array(C)
    rows = chains(C, 1, 2, 0, 3)
    cols = chains(C, 3, 2, 0, 1)
    D, P = np.zeros_like(C), np.zeros_like(C)
    for ch in rows:
        _fit_lines(C, D, ch, [0, 1], 0, window, min_len)
        _fit_lines(C, D, ch, [3, 2], 0, window, min_len)
        if pitch:
            _fit_pitch(C, P, ch, [0, 1, 2, 3], 0, pitch_window, min_len)
    for ch in cols:
        _fit_lines(C, D, ch, [0, 3], 1, window, min_len)
        _fit_lines(C, D, ch, [1, 2], 1, window, min_len)
        if pitch:
            _fit_pitch(C, P, ch, [0, 1, 2, 3], 1, pitch_window, min_len)
    N = C + alpha * D + pitch * P
    for n, i in enumerate(idx):
        out[i] = N[n].tolist()
    return out


def close_seams(quads, alpha=1., max_gap=2.):
    C = np.array([corners(q) for q in quads])
    if len(C) < 2:
        return [c.tolist() for c in C]
    parent = list(range(4 * len(C)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for ch, a1, a2, b1, b2, ax in ((None, 1, 2, 0, 3, 0), (None, 3, 2, 0, 1, 1)):
        for ch in chains(C, a1, a2, b1, b2):
            for i, j in zip(ch, ch[1:]):
                if abs((C[j, b1, ax] + C[j, b2, ax] - C[i, a1, ax] - C[i, a2, ax]) / 2) < max_gap:
                    parent[find(4 * i + a1)] = find(4 * j + b1)
                    parent[find(4 * i + a2)] = find(4 * j + b2)
    groups = {}
    for n in range(4 * len(C)):
        groups.setdefault(find(n), []).append(n)
    N = C.copy()
    for g in groups.values():
        if len(g) > 1:
            m = np.mean([C[n // 4, n % 4] for n in g], axis=0)
            for n in g:
                N[n // 4, n % 4] = C[n // 4, n % 4] + alpha * (m - C[n // 4, n % 4])
    return N.tolist()


def even_seams(quads, alpha=1., max_gap=2., target=None):
    C = np.array([corners(q) for q in quads])
    if len(C) < 2:
        return [c.tolist() for c in C]
    D = np.zeros_like(C)
    for a1, a2, b1, b2, ax in ((1, 2, 0, 3, 0), (3, 2, 0, 1, 1)):
        pairs = [(i, j) for ch in chains(C, a1, a2, b1, b2) for i, j in zip(ch, ch[1:])]
        gaps = {(i, j): (C[j, b1, ax] + C[j, b2, ax] - C[i, a1, ax] - C[i, a2, ax]) / 2 for i, j in pairs}
        ok = [g for g in gaps.values() if abs(g) < max_gap]
        if len(ok) < 3:
            continue
        t = float(np.median(ok)) if target is None else target
        for (i, j), g in gaps.items():
            if abs(g) < max_gap:
                m = alpha * (g - t) / 2
                D[i, a1, ax] += m; D[i, a2, ax] += m; D[j, b1, ax] -= m; D[j, b2, ax] -= m
    return (C + D).tolist()
