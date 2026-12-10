"""F1_TIoU, F1_TEXT and the combined competition score."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")
W_LOC, W_TEXT = 0.7, 0.3
IOU_CONSTRAINT = 0.5


def to_polygon(points):
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    if len(pts) < 3:
        return None
    p = Polygon(pts)
    if not p.is_valid:
        p = make_valid(p)
        if p.geom_type == "GeometryCollection":
            polys = [g for g in p.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
            if not polys:
                return None
            p = max(polys, key=lambda g: g.area)
    return p if p.area > 0 else None


def _f(x):
    return 1.0 if x <= 0.01 else 1.0 - x


def score_matrices(gt_polys, pred_polys, other_gt_polys=None):
    n_g, n_p = len(gt_polys), len(pred_polys)
    iou = np.zeros((n_g, n_p))
    tr = np.zeros((n_g, n_p))
    tp = np.zeros((n_g, n_p))
    if not n_g or not n_p:
        return iou, tr, tp

    pred_bounds = [p.bounds for p in pred_polys]
    for i, g in enumerate(gt_polys):
        gb = g.bounds
        for j, d in enumerate(pred_polys):
            pb = pred_bounds[j]
            if gb[2] < pb[0] or pb[2] < gb[0] or gb[3] < pb[1] or pb[3] < gb[1]:
                continue
            inter = g.intersection(d).area
            if inter <= 0:
                continue
            union = g.area + d.area - inter
            v = inter / union if union > 0 else 0.0
            iou[i, j] = v

            ct = g.area - inter
            tr[i, j] = v * _f(ct / g.area)

            ot = 0.0
            if other_gt_polys is not None:
                others = [o for k, o in enumerate(other_gt_polys) if o is not g]
                if others:
                    hit = [o for o in others if d.intersects(o)]
                    if hit:
                        spill = d.intersection(unary_union(hit))
                        ot = max(0.0, spill.area - spill.intersection(g).area)
            tp[i, j] = v * _f(ot / d.area) if d.area > 0 else 0.0
    return iou, tr, tp


def match(iou, thr=IOU_CONSTRAINT, mode="index"):
    if iou.size == 0:
        return []
    if mode == "hungarian":
        gi, pj = linear_sum_assignment(-iou)
        return [(int(i), int(j)) for i, j in zip(gi, pj) if iou[i, j] > thr]
    if mode == "greedy":
        order = np.argsort(-iou, axis=None)
    else:
        order = np.arange(iou.size)
    pairs, ug, up = [], set(), set()
    for flat in order:
        i, j = divmod(int(flat), iou.shape[1])
        if iou[i, j] <= thr or i in ug or j in up:
            continue
        ug.add(i)
        up.add(j)
        pairs.append((i, j))
    return pairs


def accumulate(gt_by_img, pred_by_img, thr=IOU_CONSTRAINT, scoring="tiou",
               matching="index", ot_scope="all"):
    acc = {c: {"tp_r": 0.0, "tp_p": 0.0, "n_gt": 0, "n_pred": 0, "pairs": []} for c in CLASSES}
    for img in set(gt_by_img) | set(pred_by_img):
        gts = gt_by_img.get(img, [])
        preds = pred_by_img.get(img, [])
        all_polys = [x["poly"] for x in gts]
        for c in CLASSES:
            g = [x for x in gts if x["label"] == c]
            p = [x for x in preds if x["label"] == c]
            a = acc[c]
            a["n_gt"] += len(g)
            a["n_pred"] += len(p)
            if not g or not p:
                continue
            if scoring != "tiou" or ot_scope == "none":
                others = None
            elif ot_scope == "same_class":
                others = [x["poly"] for x in g]
            else:
                others = all_polys
            iou, tr, tp = score_matrices([x["poly"] for x in g], [x["poly"] for x in p], others)
            for i, j in match(iou, thr, matching):
                if scoring == "tiou":
                    cr, cp = tr[i, j], tp[i, j]
                elif scoring == "iou":
                    cr = cp = iou[i, j]
                else:
                    cr = cp = 1.0
                a["tp_r"] += cr
                a["tp_p"] += cp
                a["pairs"].append((img, g[i], p[j], float(iou[i, j])))
    return acc


def f1_from(acc, aggregation="micro", classes=CLASSES):
    per = {}
    for c in classes:
        a = acc[c]
        prec = a["tp_p"] / a["n_pred"] if a["n_pred"] else 0.0
        rec = a["tp_r"] / a["n_gt"] if a["n_gt"] else 0.0
        per[c] = (prec, rec, 2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    if aggregation == "macro":
        present = [c for c in classes if acc[c]["n_gt"] or acc[c]["n_pred"]]
        overall = float(np.mean([per[c][2] for c in present])) if present else 0.0
    else:
        tp_p = sum(acc[c]["tp_p"] for c in classes)
        tp_r = sum(acc[c]["tp_r"] for c in classes)
        n_p = sum(acc[c]["n_pred"] for c in classes)
        n_g = sum(acc[c]["n_gt"] for c in classes)
        prec = tp_p / n_p if n_p else 0.0
        rec = tp_r / n_g if n_g else 0.0
        overall = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return overall, per


def text_f1(acc, scorer, empty_score=0.0, denominator="matched", n_gt_anomaly=None):
    cands, refs, blanks = [], [], 0
    for c in ANOMALY:
        for _img, g, p, _iou in acc[c]["pairs"]:
            ref = (g.get("reason") or "").strip()
            if not ref:
                continue
            hyp = (p.get("reason") or "").strip()
            if not hyp:
                blanks += 1
                continue
            cands.append(hyp)
            refs.append(ref)

    total = float(scorer.score(cands, refs)[2].numpy().sum()) if cands else 0.0
    total += blanks * empty_score

    if denominator == "matched":
        n = len(cands) + blanks
    elif denominator == "submitted":
        n = sum(acc[c]["n_pred"] for c in ANOMALY)
    elif denominator == "gt":
        n = n_gt_anomaly if n_gt_anomaly is not None else sum(acc[c]["n_gt"] for c in ANOMALY)
    else:
        raise ValueError(f"unknown denominator {denominator!r}")
    return (total / n if n else 0.0), len(cands) + blanks


def combined(f1_loc, f1_text):
    return W_LOC * f1_loc + W_TEXT * f1_text
