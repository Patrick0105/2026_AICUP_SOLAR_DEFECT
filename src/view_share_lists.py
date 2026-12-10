"""New-site hotspot flags that disagree with the other views of the same module."""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
from shapely.geometry import Polygon


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def iou(a, b):
    i = a.intersection(b).area
    return i / (a.area + b.area - i + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--probs", default="outputs/ir/hot_cls_test.json", help="the module quads, in the cache's order")
    ap.add_argument("--views", default="outputs/ir/module_views_new.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--min-link", type=float, default=0.5)
    ap.add_argument("--max-share", type=float, default=0.5, help="a flag is a minority flag below this share of flagged other views")
    ap.add_argument("--high", type=float, default=0.75)
    ap.add_argument("--min-others", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    probs = json.load(open(a.probs))["frames"]
    site = json.load(open(a.sites))
    sub = json.load(open(a.sub, encoding="utf-8"))
    idx = {}
    for k in sorted(probs):
        if site[os.path.basename(k)] == "new":
            for i in range(len(probs[k])):
                idx[(k, i)] = len(idx)
    rows, cols = [], []
    for key, lst in json.load(open(a.views)).items():
        k, i = key.rsplit("|", 1)
        u = idx.get((k, int(i)))
        if u is None:
            continue
        for k2, i2, s in lst:
            v = idx.get((k2, int(i2)))
            if v is not None and s >= a.min_link:
                rows.append(u)
                cols.append(v)
    n = len(idx)
    _, lab = cg.connected_components(sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    flag, twin = {}, {}
    for k in sorted({k for k, _ in idx}):
        hot = [poly(o["points"]) for o in sub[k] if o["label"] == "hotspot"]
        sol = [poly(o["points"]) for o in sub[k] if o["label"] == "solar_panel"]
        for i, o in enumerate(probs[k]):
            g = poly(o["points"])
            flag[(k, i)] = any(iou(g, h) >= 0.5 for h in hot)
            twin[(k, i)] = flag[(k, i)] and any(iou(g, s) >= 0.5 for s in sol)
    members = collections.defaultdict(list)
    for key, j in idx.items():
        members[lab[j]].append(key)
    hedged, bare, rest, stats = [], [], [], collections.Counter()
    for keys in members.values():
        for key in keys:
            if not flag[key]:
                continue
            others = [flag[x] for x in keys if x != key]
            share = float(np.mean(others)) if others else None
            stats["no other view" if share is None else "minority" if share < a.max_share else "majority"] += 1
            if share is not None and share < a.max_share:
                (hedged if twin[key] else bare).append([key[0], key[1]])
            elif twin[key]:
                rest.append([key[0], key[1]])
    high, mid = [], []
    for keys in members.values():
        for key in keys:
            others = [flag[x] for x in keys if x != key]
            if flag[key] or len(others) < a.min_others:
                continue
            share = float(np.mean(others))
            if share >= a.high:
                high.append([key[0], key[1], round(share, 3)])
            elif share >= a.max_share:
                mid.append([key[0], key[1], round(share, 3)])
    high.sort()
    mid.sort()
    hedged.sort()
    bare.sort()
    rest.sort()
    json.dump({"_how": f"python src/view_share_lists.py --sub {a.sub} (links >= {a.min_link}, share < {a.max_share})",
               "flags": dict(stats), "hedged": hedged, "bare": bare, "hedged_majority": rest,
               "unflagged_high": high, "unflagged_mid": mid}, open(a.out, "w"), indent=1)
    print(f"{sum(flag.values())} new-site flags: {dict(stats)}; minority flags with a twin {len(hedged)}, without {len(bare)}; "
          f"other flags with a twin {len(rest)}; unflagged views of modules flagged in >= {a.high} of their other views {len(high)}, "
          f"in {a.max_share}-{a.high} {len(mid)} -> {a.out}")


if __name__ == "__main__":
    main()
