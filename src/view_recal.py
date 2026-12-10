"""Hotspot probability per view from the per-view score and the cross-view share."""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
from scipy.optimize import least_squares
from shapely.geometry import Polygon


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def iou(a, b):
    i = a.intersection(b).area
    return i / (a.area + b.area - i + 1e-9)


def flags_of(sub, probs, keys):
    out = {}
    for k in keys:
        hot = [poly(o["points"]) for o in sub[k] if o["label"] == "hotspot"]
        sol = [poly(o["points"]) for o in sub[k] if o["label"] == "solar_panel"]
        for i, o in enumerate(probs[k]):
            g = poly(o["points"])
            f = any(iou(g, h) >= 0.5 for h in hot)
            out[(k, i)] = (f, f and any(iou(g, s) >= 0.5 for s in sol))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="the submission whose flags the lists are written against")
    ap.add_argument("--ref", default="outputs/2026-11-14/03_obbeor12w16.json", help="the submission of the reference flags")
    ap.add_argument("--llp", default="outputs/ir/llp_hotspot_1028.json")
    ap.add_argument("--groups15", default="outputs/ir/twins_minority_1115.json")
    ap.add_argument("--groups16", default="outputs/ir/twins_views_1116.json")
    ap.add_argument("--measured", default="hedged=0.309,hedged_majority=0.514,bare=0.507,unflagged_high=0.368")
    ap.add_argument("--rest", type=float, default=0.67, help="soft target for the reference flags outside the measured groups")
    ap.add_argument("--probs", default="outputs/ir/hot_cls_test.json")
    ap.add_argument("--views", default="outputs/ir/module_views_new.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--cut", type=float, default=0.36, help="the break-even hotspot share of TIoU_hotspot")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    probs = json.load(open(a.probs))["frames"]
    site = json.load(open(a.sites))
    keys = sorted(k for k in probs if site[os.path.basename(k)] == "new")
    idx = {(k, i): n for n, (k, i) in enumerate((k, i) for k in keys for i in range(len(probs[k])))}
    rows, cols = [], []
    for key, lst in json.load(open(a.views)).items():
        k, i = key.rsplit("|", 1)
        u = idx.get((k, int(i)))
        if u is None:
            continue
        for k2, i2, s in lst:
            v = idx.get((k2, int(i2)))
            if v is not None and s >= 0.5:
                rows.append(u)
                cols.append(v)
    _, lab = cg.connected_components(sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(idx), len(idx))), directed=False)
    ref = flags_of(json.load(open(a.ref, encoding="utf-8")), probs, keys)
    members = collections.defaultdict(list)
    for x, n in idx.items():
        members[lab[n]].append(x)
    share = {}
    for xs in members.values():
        f = np.array([ref[x][0] for x in xs], float)
        for j, x in enumerate(xs):
            share[x] = (f.sum() - f[j]) / (len(xs) - 1) if len(xs) > 1 else 0.5
    llp = {(k.rsplit("|", 1)[0], int(k.rsplit("|", 1)[1])): v for k, v in json.load(open(a.llp))["pred"].items()}
    lp = {x: float(np.log(max(llp[x], 1e-3) / max(1 - llp[x], 1e-3))) for x in idx if x in llp}

    def score(theta, xs):
        return 1 / (1 + np.exp(-(theta[0] + theta[1] * np.array([lp[x] for x in xs]) + theta[2] * (np.array([share[x] for x in xs]) - 0.5))))

    g15, g16 = json.load(open(a.groups15)), json.load(open(a.groups16))
    groups = {}
    for item in a.measured.split(","):
        name, h = item.split("=")
        src = g15 if name in g15 else g16
        groups[name] = ([x for x in ((e[0], e[1]) for e in src[name]) if x in lp], float(h))
    named = {x for xs, _ in groups.values() for x in xs}
    rest = [x for x in idx if ref[x][0] and x not in named and x in lp]

    def resid(theta):
        return [score(theta, xs).mean() - h for xs, h in groups.values()] + [0.5 * (score(theta, rest).mean() - a.rest)]

    fit = min((least_squares(resid, [0.0, b0, c0]) for b0 in (0.3, 0.6, 1.0) for c0 in (0.0, 2.0, 4.0)), key=lambda o: o.cost)
    theta = fit.x
    print(f"logit h = {theta[0]:+.3f} {theta[1]:+.3f} * logit(llp) {theta[2]:+.3f} * (share - 0.5)")
    for name, (xs, h) in groups.items():
        print(f"  {name:16s} n {len(xs):4d}  measured {h:.3f}  fitted {score(theta, xs).mean():.3f}")
    print(f"  {'other ref flags':16s} n {len(rest):4d}  assumed  {a.rest:.3f}  fitted {score(theta, rest).mean():.3f}")
    allx = sorted(lp)
    q = dict(zip(allx, score(theta, allx)))
    cur = flags_of(json.load(open(a.sub, encoding="utf-8")), probs, keys)
    drop = sorted([x[0], x[1], round(float(q[x]), 4)] for x in allx if cur[x][0] and q[x] < a.cut)
    add = sorted([x[0], x[1], round(float(q[x]), 4)] for x in allx if not cur[x][0] and q[x] >= a.cut)
    low_bare = [[k, i] for k, i, _ in drop if not cur[(k, i)][1]]
    json.dump({"_how": f"python src/view_recal.py --sub {a.sub} (ref {a.ref}, llp {a.llp}, measured {a.measured}, rest {a.rest}, cut {a.cut})",
               "theta": [round(float(t), 4) for t in theta], "drop": drop, "add": add, "low_bare": low_bare},
              open(a.out, "w"), indent=1)
    print(f"{sum(f for f, _ in cur.values())} flags in --sub; below {a.cut}: {len(drop)} (mean {np.mean([d[2] for d in drop]):.3f}; "
          f"{len(low_bare)} without a twin); unflagged at or above: {len(add)} (mean {np.mean([d[2] for d in add]):.3f}) -> {a.out}")


if __name__ == "__main__":
    main()
