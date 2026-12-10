"""Cross-view share of new-site hotspot flags from direct neighbours."""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np

from view_recal import flags_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--probs", default="outputs/ir/hot_cls_test.json", help="the module quads, in the cache's order")
    ap.add_argument("--views", default="outputs/ir/module_views_new.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--min-link", type=float, default=0.5)
    ap.add_argument("--min-nb", type=int, default=2, help="direct neighbours needed for a share")
    ap.add_argument("--max-share", type=float, default=0.5)
    ap.add_argument("--bare", action="append", default=[], help="path:list of flags to count as bare (their twin is about to go)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-out")
    ap.add_argument("--drop-which", choices=("twin", "bare", "both"), default="twin", help="the minority flags --drop-out names")
    a = ap.parse_args()
    probs = json.load(open(a.probs))["frames"]
    site = json.load(open(a.sites))
    keys = sorted(k for k in probs if site[os.path.basename(k)] == "new")
    cur = flags_of(json.load(open(a.sub, encoding="utf-8")), probs, keys)
    for item in a.bare:
        path, name = item.rsplit(":", 1)
        for e in json.load(open(path))[name]:
            if (e[0], e[1]) in cur:
                cur[(e[0], e[1])] = (cur[(e[0], e[1])][0], False)
    nb = collections.defaultdict(set)
    for key, lst in json.load(open(a.views)).items():
        k, i = key.rsplit("|", 1)
        u = (k, int(i))
        if u not in cur:
            continue
        for k2, i2, s in lst:
            v = (k2, int(i2))
            if s >= a.min_link and v in cur and v != u:
                nb[u].add(v)
                nb[v].add(u)
    share = {x: float(np.mean([cur[y][0] for y in nb[x]])) for x in cur if len(nb[x]) >= a.min_nb}
    flags = [x for x in cur if cur[x][0]]
    minority = sorted(x for x in flags if x in share and share[x] < a.max_share)
    twin = [x for x in minority if cur[x][1]]
    bare = [x for x in minority if not cur[x][1]]
    bins = collections.Counter(("no share" if x not in share else "<.25" if share[x] < .25 else "<.5" if share[x] < .5
                                else "<.75" if share[x] < .75 else ">=.75") for x in flags)
    how = (f"python src/view_direct_lists.py --sub {a.sub} (direct links >= {a.min_link}, >= {a.min_nb} neighbours, "
           f"share < {a.max_share}" + (f", bare: {', '.join(a.bare)}" if a.bare else "") + ")")
    json.dump({"_how": how, "minority_twin": [list(x) for x in twin], "minority_bare": [list(x) for x in bare],
               "details": [[k, i, round(share[(k, i)], 3), len(nb[(k, i)]), cur[(k, i)][1]] for k, i in minority]},
              open(a.out, "w"), indent=1)
    if a.drop_out:
        which = {"twin": twin, "bare": bare, "both": minority}[a.drop_which]
        name = {"twin": "minority_twin", "bare": "minority_bare", "both": "minority"}[a.drop_which]
        json.dump({"_how": how + (f" --drop-which {a.drop_which}" if a.drop_which != "twin" else "") + f": the {name} flags",
                   "drop": [[k, i, round(share[(k, i)], 3)] for k, i in which], "add": []}, open(a.drop_out, "w"), indent=1)
    print(f"{len(flags)} new-site flags in --sub ({sum(cur[x][1] for x in flags)} with a twin); direct share: {dict(sorted(bins.items()))}")
    print(f"minority of their direct neighbours: {len(minority)} = {len(twin)} with a twin + {len(bare)} bare -> {a.out}"
          + (f", {a.drop_out}" if a.drop_out else ""))


if __name__ == "__main__":
    main()
