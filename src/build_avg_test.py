"""Corner averaging of several outline estimators for every cached test quad (outline recipes)."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from kit_tiou import align, match_outlines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--sites-file", default="outputs/ir/sites.json")
    ap.add_argument("--mod", required=True)
    ap.add_argument("--sites", default="new,old")
    ap.add_argument("--min-parts", type=int, default=2)
    ap.add_argument("--trim", type=float, default=0.0, help="cut this share of the parts at each end per coordinate")
    ap.add_argument("--out", required=True)
    ap.add_argument("sources", nargs="+")
    args = ap.parse_args()
    cache = json.load(open(args.cache)); site = json.load(open(args.sites_file))
    srcs = []
    for s in args.sources:
        name, rest = s.split("=", 1)
        kind, path = rest.split(":", 1)
        srcs.append((name, kind, json.load(open(path)) if kind != "cache" else None))
    sites = set(args.sites.split(","))
    out, n_avg, n_q = {}, 0, 0
    for k in sorted(cache):
        if f"/{args.mod}/" not in k or site[os.path.basename(k)] not in sites:
            continue
        quads = cache[k]["quads"]
        per = []
        for name, kind, data in srcs:
            if kind == "cache":
                per.append(quads)
            elif kind == "indexed":
                per.append(data.get(k, [None] * len(quads)))
            elif kind == "indexedfb":
                per.append([q if v is None else v for q, v in zip(quads, data.get(k, [None] * len(quads)))])
            else:
                inst = data.get(k, [])
                inst = inst["quads"] if isinstance(inst, dict) else inst
                per.append(match_outlines(quads, inst, 0.7, "swap"))
        row = []
        for i in range(len(quads)):
            parts = [p[i] for p in per if p[i] is not None]
            if len(parts) < args.min_parts:
                row.append(None); continue
            if args.trim > 0:
                st = np.sort(np.stack([np.asarray(align(p, parts[0]), float) for p in parts]), axis=0)
                c = int(np.floor(args.trim * len(parts)))
                v = st[c:len(parts) - c].mean(axis=0)
            else:
                v = sum(align(p, parts[0]) for p in parts) / len(parts)
            row.append([[round(float(x), 2), round(float(y), 2)] for x, y in v])
        out[k] = row
        n_avg += sum(r is not None for r in row); n_q += len(quads)
    json.dump(out, open(args.out, "w"))
    print(f"avg test quads: {n_avg} of {n_q} {args.mod} quads ({args.sites}) from {len(srcs)} sources, "
          f"min {args.min_parts} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
