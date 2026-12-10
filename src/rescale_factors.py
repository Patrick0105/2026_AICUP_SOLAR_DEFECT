"""Size compensation of an outline source relative to the reference it replaces."""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from kit_tiou import poly


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outline", required=True)
    ap.add_argument("--mod", required=True)
    ap.add_argument("--sub", default="outputs/BEST_submission.json")
    ap.add_argument("--ref", default=None, help="indexed reference file (default: the cached rectangles)")
    ap.add_argument("--labels", default="solar_panel,hotspot,crack")
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--sites-file", default="outputs/ir/sites.json")
    args = ap.parse_args()
    cache, site = json.load(open(args.cache)), json.load(open(args.sites_file))
    out, sub = json.load(open(args.outline)), json.load(open(args.sub))
    ref = json.load(open(args.ref)) if args.ref else None
    labels = set(args.labels.split(","))
    ratios = collections.defaultdict(list)
    for k, row in out.items():
        if f"/{args.mod}/" not in k:
            continue
        qs = [poly(q) for q in cache[k]["quads"]]
        lab = collections.defaultdict(set)
        for o in sub.get(k, []):
            if o["label"] not in labels or not qs:
                continue
            p = poly(o["points"])
            j = max(range(len(qs)), key=lambda j: qs[j].intersection(p).area)
            if qs[j].intersection(p).area / qs[j].union(p).area > 0.8:
                lab[j].add(o["label"])
        for j, a in enumerate(row):
            if a is None:
                continue
            r = ref[k][j] if ref is not None and k in ref else (cache[k]["quads"][j] if ref is None else None)
            if r is None:
                continue
            for l in lab[j]:
                ratios[(l, site[os.path.basename(k)])].append(poly(a).area / poly(r).area)
    for (l, s), v in sorted(ratios.items()):
        m = float(np.median(v))
        print(f"{args.mod} {l:12s} {s}: {len(v):6d} outlines, area ratio median {m:.4f} -> rescale x{1 / np.sqrt(m):.4f}")


if __name__ == "__main__":
    main()
