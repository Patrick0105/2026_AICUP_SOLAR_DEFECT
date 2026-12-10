"""Replace U-Net quads that swallowed several modules by the YOLO instances inside them."""
from __future__ import annotations

from kit_tiou import poly


def merged_replacements(quads, yolo, conf=None, min_inside=2, max_frac=0.7, nms=0.3, min_cov=0.0, grid=False,
                        lattice_fit=False, snap=None, min_rel=0.4):
    Y = [poly(q) for q in yolo]
    order = sorted(range(len(Y)), key=lambda j: -(conf[j] if conf else 0))
    a_frame = sorted(y.area for y in Y)[len(Y) // 2] if Y else 0.0
    order = [j for j in order if Y[j].area >= min_rel * a_frame]
    used, out = set(), {}
    for i, q in enumerate(quads):
        u = poly(q)
        inside = [j for j in order if j not in used and Y[j].area < max_frac * u.area and u.contains(Y[j].centroid)]
        if nms is not None:
            kept = []
            for j in inside:
                if all(Y[j].intersection(Y[m]).area <= nms * min(Y[j].area, Y[m].area) for m in kept):
                    kept.append(j)
            inside = kept
        cov = sum(Y[j].intersection(u).area for j in inside) / u.area if inside else 0.0
        if len(inside) >= min_inside and cov >= min_cov:
            out[i] = [yolo[j] for j in inside]
            used.update(inside)
    if lattice_fit and out:
        import numpy as np
        inst = [q for qs in out.values() for q in qs]
        size = module_size(inst)
        area = np.array([poly(q).area for q in inst]); single = np.median(area)
        for i, qs in list(out.items()):
            cen = [np.mean(np.float64(q), 0) for q in qs if 0.6 * single <= poly(q).area <= 1.6 * single]
            cells = lattice(quads[i], size, cen)
            if cells is not None and snap is not None:
                singles = [q for q in qs if 0.6 * single <= poly(q).area <= 1.6 * single]
                S = [poly(q) for q in singles]
                taken, snapped = set(), []
                for c in cells:
                    pc = poly(c)
                    best, bj = 0.0, -1
                    for j, sq in enumerate(S):
                        if j in taken or not pc.intersects(sq):
                            continue
                        v = pc.intersection(sq).area / pc.union(sq).area
                        if v > best:
                            best, bj = v, j
                    if best >= snap:
                        taken.add(bj); snapped.append(singles[bj])
                    else:
                        snapped.append(c)
                cells = snapped
            if cells is not None:
                out[i] = cells
    if grid and out:
        size = module_size([q for qs in out.values() for q in qs])
        out = {i: [p for q in qs for p in grid_split(q, size)] for i, qs in out.items()}
    return out


def module_size(quads):
    import cv2
    import numpy as np
    s = np.array([sorted(cv2.minAreaRect(np.float32(q))[1]) for q in quads])
    return float(np.median(s[:, 0])), float(np.median(s[:, 1]))


def grid_split(q, size, tol=0.25):
    import cv2
    import numpy as np
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.float32(q))
    a, b = size
    best = None
    for mw, mh in ((a, b), (b, a)):
        nx, ny = max(int(round(w / mw)), 1), max(int(round(h / mh)), 1)
        err = max(abs(w / nx / mw - 1), abs(h / ny / mh - 1))
        if best is None or err < best[0]:
            best = (err, nx, ny)
    err, nx, ny = best
    if nx * ny == 1 or err > tol:
        return [q]
    box = cv2.boxPoints(((cx, cy), (w, h), ang))
    p0, p1, p2 = box[0], box[1], box[2]
    u, v = (p1 - p0), (p2 - p1)
    if abs(np.linalg.norm(u) - w) > abs(np.linalg.norm(u) - h):
        nx, ny = ny, nx
    out = []
    for i in range(nx):
        for j in range(ny):
            c0 = p0 + u * (i / nx) + v * (j / ny)
            out.append([c0.tolist(), (c0 + u / nx).tolist(), (c0 + u / nx + v / ny).tolist(), (c0 + v / ny).tolist()])
    return out


def lattice(q, size, centers=None, tol=0.15):
    import cv2
    import numpy as np
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.float32(q))
    box = cv2.boxPoints(((cx, cy), (w, h), ang))
    p0, p1, p2 = box[0], box[1], box[2]
    u, v = p1 - p0, p2 - p1
    lu, lv = np.linalg.norm(u), np.linalg.norm(v)
    a, b = size
    cands = []
    for mu, mv in ((a, b), (b, a)):
        n0, m0 = max(int(round(lu / mu)), 1), max(int(round(lv / mv)), 1)
        for nx in {max(n0 - 1, 1), n0, n0 + 1}:
            for ny in {max(m0 - 1, 1), m0, m0 + 1}:
                err = max(abs(lu / nx / mu - 1), abs(lv / ny / mv - 1))
                if nx * ny > 1 and err <= tol:
                    cands.append((err, nx, ny))
    if not cands:
        return None
    if centers is not None and len(centers):
        C = np.float64(centers)
        rel = np.linalg.solve(np.c_[u, v], (C - p0).T).T
        def miss(nx, ny):
            du = np.abs(rel[:, 0] * nx - np.floor(rel[:, 0] * nx) - 0.5)
            dv = np.abs(rel[:, 1] * ny - np.floor(rel[:, 1] * ny) - 0.5)
            return float(np.mean(np.hypot(du, dv)))
        err, nx, ny = min(cands, key=lambda c: (miss(c[1], c[2]), c[0]))
    else:
        err, nx, ny = min(cands)
    out = []
    for i in range(nx):
        for j in range(ny):
            c0 = p0 + u * (i / nx) + v * (j / ny)
            out.append([c0.tolist(), (c0 + u / nx).tolist(), (c0 + u / nx + v / ny).tolist(), (c0 + v / ny).tolist()])
    return out
