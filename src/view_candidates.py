"""Physical modules of the new site and the unflagged views of mostly flagged modules."""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import llp_hotspot as L


def components(ix, views_path):
    n = len(ix.ids)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for key, lst in json.load(open(views_path)).items():
        k, i = key.rsplit("|", 1)
        a = ix.pos[(k, int(i))]
        for kk, jj, _ in lst:
            ra, rb = find(a), find(ix.pos[(kk, jj)])
            if ra != rb:
                parent[ra] = rb
    return np.array([find(j) for j in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--views", default="outputs/ir/module_views_new.json")
    ap.add_argument("--flags", required=True, help="upload whose hotspot flags define the physical modules' shares")
    ap.add_argument("--min-share", type=float, default=0.5)
    ap.add_argument("--exclude", nargs="*", default=["outputs/ir/llp_hotspot_1021c.json:near_add"],
                    help="path:key lists of modules to leave out (already measured)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ix = L.Index(json.load(open(args.cache)), json.load(open(args.sites)))
    n = len(ix.ids)
    comp = components(ix, args.views)
    hot, _ = ix.boxes(args.flags, "hotspot")
    flag = np.zeros(n, bool)
    flag[list(hot)] = True
    members = collections.defaultdict(list)
    for j, c in enumerate(comp):
        members[c].append(j)
    share = np.zeros(n)
    for js in members.values():
        share[js] = flag[js].mean()
    has_dot = np.zeros(n, bool)
    for r in json.load(open("outputs/ir/dots_new_1017c.json")):
        has_dot[ix.pos[(r["key"], r["i"])]] = True
    excluded = set()
    for spec in args.exclude:
        path, key = spec.rsplit(":", 1)
        excluded |= {ix.pos[(k, i)] for k, i, *_ in json.load(open(path))[key]}
    cand = [j for j in range(n) if not flag[j] and has_dot[j] and share[j] >= args.min_share and j not in excluded]
    out = {"_why": __doc__.split("\n\n")[1], "flags": args.flags, "min_share": args.min_share,
           "physical_modules": int(len(members)),
           "xview": [[*ix.ids[j], round(float(share[j]), 3)] for j in cand]}
    json.dump(out, open(args.out, "w"), indent=0)
    print(f"{len(members)} physical modules for {n} views; xview candidates (unflagged, dot, module flagged >= "
          f"{args.min_share:.2f} of its views, not excluded): {len(cand)} -> {args.out}")


if __name__ == "__main__":
    main()
