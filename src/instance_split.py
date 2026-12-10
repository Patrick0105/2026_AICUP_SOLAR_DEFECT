"""Split merged solar boxes that contain two or more module-sized instances."""
from __future__ import annotations

import json

import numpy as np

from kit_tiou import poly


def load_raw(path):
    d = json.load(open(path))
    if "frames" in d:
        return {k: [q for q, c, cf in v] for k, v in d["frames"].items()}
    return {k: (v.get("quads", []) if isinstance(v, dict) else v) for k, v in d.items()}


def valid(quads):
    return [q for q in quads if q is not None and len(q) == 4 and poly(q).area > 0]


def sides(q):
    q = np.asarray(q, float)
    return (np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))) / 2, (np.hypot(*(q[2] - q[1])) + np.hypot(*(q[3] - q[0]))) / 2


def cells(q, nu, nv):
    q = np.asarray(q, float)

    def at(u, v):
        return ((1 - v) * ((1 - u) * q[0] + u * q[1]) + v * ((1 - u) * q[3] + u * q[2])).tolist()

    return [[at(i / nu, j / nv), at((i + 1) / nu, j / nv), at((i + 1) / nu, (j + 1) / nv), at(i / nu, (j + 1) / nv)]
            for j in range(nv) for i in range(nu)]


def split_box(box, others, a, b, max_rel=0.75, min_merged=1.6, size=(0.6, 1.4)):
    if len(others) < 3:
        return None
    med = float(np.median([poly(q).area for q in others]))
    P = poly(box)
    if P.area < min_merged * med:
        return None

    def pieces(insts):
        return sum(poly(q).area < max_rel * P.area and size[0] * med <= poly(q).area <= size[1] * med
                   and P.contains(poly(q).centroid) for q in insts)

    n = min(pieces(a), pieces(b))
    if n < 2:
        return None
    su, sv = sides(box)
    aspect = float(np.median([max(s) / min(s) for s in map(sides, others)]))
    grids = [(c, n // c) for c in range(1, n + 1) if n % c == 0]
    nu, nv = min(grids, key=lambda g: abs(np.log(max(su / g[0], sv / g[1]) / min(su / g[0], sv / g[1])) - np.log(aspect)))
    return cells(box, nu, nv)
