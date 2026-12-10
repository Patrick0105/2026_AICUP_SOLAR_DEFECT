"""Averaged outlines for boxes cut out of merged far-view quads (yolo_split.average)."""
from __future__ import annotations

import json

import numpy as np
from shapely.geometry import Polygon

from kit_tiou import align


def _poly(q):
    p = Polygon(q)
    return p if p.is_valid else p.buffer(0)


def _quads(v):
    q4 = v.get("quads4")
    if q4 and all(q is not None and len(q) == 4 for q in q4):
        return q4
    return [q for q in v.get("quads", []) if q is not None and len(q) == 4]


def average_split(reps, site_of, cfg):
    sites = set(cfg.get("sites", ["old"]))
    min_iou = cfg.get("min_iou", 0.5)
    dumps = {name: json.load(open(path)) for name, path in cfg["dumps"].items()}
    match, pairs = {}, {name: [] for name in dumps}
    for k in sorted(reps):
        if site_of(k) not in sites:
            continue
        boxes = [(i, n, np.float64(q)) for i, qs in sorted(reps[k].items()) for n, q in enumerate(qs) if len(q) == 4]
        B = [_poly(q.tolist()) for _, _, q in boxes]
        for name, d in dumps.items():
            Q = _quads(d.get(k) or {})
            P = [_poly(q) for q in Q]
            for (i, n, q), pb in zip(boxes, B):
                best, bj = 0.0, -1
                for j, pp in enumerate(P):
                    if not pb.intersects(pp):
                        continue
                    v = pb.intersection(pp).area / pb.union(pp).area
                    if v > best:
                        best, bj = v, j
                if best >= min_iou:
                    a = align(np.float64(Q[bj]), q)
                    match.setdefault((k, i, n), {})[name] = a
                    pairs[name].append((q, a))
    stats = {}
    for name, P in pairs.items():
        if not P:
            continue
        off = np.median([a.mean(0) - q.mean(0) for q, a in P], axis=0)
        size = float(np.median([np.sqrt(_poly(a.tolist()).area / max(_poly(q.tolist()).area, 1e-9)) for q, a in P]))
        stats[name] = (off, size, len(P))
    out = {}
    for (k, i, n), ms in match.items():
        q = np.float64(reps[k][i][n])
        parts = [q]
        for name, a in ms.items():
            off, size, _ = stats[name]
            c = a.mean(0)
            parts.append((a - c) / size + c - off)
        out[(k, i, n)] = (sum(parts) / len(parts)).tolist()
    return out, stats
