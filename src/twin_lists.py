"""New-site hotspot flags that keep their solar_panel twin box."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import llp_hotspot as L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--gained-from", default="2026-10-20/03_llp_reselect")
    ap.add_argument("--gained-to", default="2026-10-21/01_llp_round2")
    ap.add_argument("--best", default="2026-10-20/03_llp_reselect", help="upload whose flags and twins are the base")
    ap.add_argument("--llp", default="outputs/ir/llp_hotspot_1021b.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ix = L.Index(json.load(open(args.cache)), json.load(open(args.sites)))
    (s0, _), (s1, _) = ix.boxes(args.gained_from, "solar_panel"), ix.boxes(args.gained_to, "solar_panel")
    measured = sorted(s1 - s0)
    hot, _ = ix.boxes(args.best, "hotspot")
    solar, _ = ix.boxes(args.best, "solar_panel")
    no_twin = hot - solar
    below = {ix.pos[(k, i)] for k, i, _ in json.load(open(args.llp))["below_break_even"]}
    llp_below = sorted((below & no_twin) - set(measured))
    assert not (set(measured) & hot - no_twin), "a measured module already has its twin"
    with_twin = sorted(below & (hot - no_twin))
    out = {"_why": __doc__.split("\n\n")[1],
           "measured": [list(ix.ids[j]) for j in measured if j in no_twin],
           "llp_below": [list(ix.ids[j]) for j in llp_below],
           "llp_below_with_twin": [list(ix.ids[j]) for j in with_twin]}
    json.dump(out, open(args.out, "w"), indent=0)
    print(f"measured {len(out['measured'])} (of {len(measured)} that gained a box), llp_below {len(out['llp_below'])} "
          f"(of {len(below)} flags below the break-even; {len(below & no_twin)} without a twin), "
          f"llp_below_with_twin {len(with_twin)} -> {args.out}")


if __name__ == "__main__":
    main()
