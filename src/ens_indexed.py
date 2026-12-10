"""Match several raw outline sources of one family to the cached quads (one indexed outline per quad)."""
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
    ap.add_argument("--min", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("sources", nargs="+")
    args = ap.parse_args()
    cache, site = json.load(open(args.cache)), json.load(open(args.sites_file))
    srcs = [json.load(open(p)) for p in args.sources]
    sites = set(args.sites.split(","))
    out, n_q, n_out, n_parts = {}, 0, 0, []
    for k in sorted(cache):
        if f"/{args.mod}/" not in k:
            continue
        quads = cache[k]["quads"]
        if site[os.path.basename(k)] not in sites:
            out[k] = [None] * len(quads)
            continue
        per = []
        for d in srcs:
            v = d.get(k)
            inst = (v.get("quads", []) if isinstance(v, dict) else v) or []
            per.append(match_outlines(quads, inst, 0.7, "swap") if inst else [None] * len(quads))
        row = []
        for i in range(len(quads)):
            parts = [p[i] for p in per if p[i] is not None]
            if len(parts) < args.min:
                row.append(None)
                continue
            ref = parts[0]
            row.append([[round(float(x), 2), round(float(y), 2)] for x, y in sum(align(p, ref) for p in parts) / len(parts)])
            n_parts.append(len(parts))
        out[k] = row
        n_q += len(quads)
        n_out += sum(r is not None for r in row)
    json.dump(out, open(args.out, "w"))
    print(f"ens indexed best: {len(srcs)} sources, {n_out} of {n_q} {args.mod} quads ({args.sites}) with >= {args.min} "
          f"(mean {np.mean(n_parts) if n_parts else 0:.2f} per quad) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
