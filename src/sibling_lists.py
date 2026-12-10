"""Flagged views whose physical module is unflagged in its other views."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import llp_hotspot as L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--views", default="outputs/ir/module_views_new.json")
    ap.add_argument("--base", default="2026-10-22/01_nearadd_xviewmeasure")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ix = L.Index(json.load(open(args.cache)), json.load(open(args.sites)))
    n = len(ix.ids)
    nb = [set() for _ in range(n)]
    for key, lst in json.load(open(args.views)).items():
        k, i = key.rsplit("|", 1)
        a = ix.pos[(k, int(i))]
        for kk, jj, _ in lst:
            b = ix.pos[(kk, jj)]
            nb[a].add(b); nb[b].add(a)
    hot, _ = ix.boxes(args.base, "hotspot")
    solar, _ = ix.boxes(args.base, "solar_panel")
    R = np.load("outputs/ir/module_rarity_new.npz")
    rank = np.zeros(n)
    for k, i, r in zip(R["keys"], R["idx"], R["rank"]):
        rank[ix.pos[(str(k), int(i))]] = r
    groups = {g.name: g for g in L.measured_groups(ix, rank, 1550, 0.95)}
    (sa, _), (sb, _) = ix.boxes("2026-10-20/02_oldhot_unshrink_twin8590", "hotspot"), ix.boxes("2026-10-20/03_llp_reselect", "hotspot")

    def flagged_siblings(idx):
        idx = set(int(j) for j in idx)
        return {b for a in idx for b in nb[a]} - idx & hot

    drop = flagged_siblings(sa - sb)
    struct = flagged_siblings(groups["top-row dots (removed)"].idx) | flagged_siblings(groups["junction box (removed)"].idx)
    twin_measure = sorted((struct - drop) - solar)
    out = {"_why": __doc__.split("\n\n")[1], "base": args.base,
           "drop": [[*ix.ids[j], round(float(rank[j]), 4)] for j in sorted(drop)], "add": [],
           "twin_measure": [list(ix.ids[j]) for j in twin_measure]}
    json.dump(out, open(args.out, "w"), indent=0)
    print(f"drop {len(drop)} (siblings of the 10-20 #03 drops), twin_measure {len(twin_measure)} "
          f"(of {len(struct - drop)} structural siblings; the rest already have a twin) -> {args.out}")


if __name__ == "__main__":
    main()
