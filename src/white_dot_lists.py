"""New-site flags whose hottest point never reaches the white end of the palette."""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from view_recal import flags_of


def whiteness(test_root, probs, cur):
    out = {}
    for k in sorted({k for (k, i), (f, _) in cur.items() if f}):
        im = cv2.imread(os.path.join(test_root, k))
        mn = cv2.GaussianBlur(im.min(axis=2), (3, 3), 0)
        for (kk, i), (f, _) in cur.items():
            if kk != k or not f:
                continue
            m = np.zeros(mn.shape, np.uint8)
            cv2.fillPoly(m, [np.asarray(probs[k][i]["points"]).round().astype(np.int32)], 1)
            if m.any():
                out[(k, i)] = float(mn[m > 0].max())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="the submission whose flags the list is written against")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--probs", default="outputs/ir/hot_cls_test.json", help="the module quads, in the cache's order")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--min-white", type=float, default=235.0)
    ap.add_argument("--band-lo", type=float, default=None, help="only flags at or above this whiteness count as low")
    ap.add_argument("--exclude", action="append", default=[], help="path:list of flags to leave out")
    ap.add_argument("--drop-which", choices=("all", "twin", "bare"), default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lists-out")
    a = ap.parse_args()
    probs = json.load(open(a.probs))["frames"]
    site = json.load(open(a.sites))
    keys = sorted(k for k in probs if site[os.path.basename(k)] == "new" and "/IR/" in k)
    cur = flags_of(json.load(open(a.sub, encoding="utf-8")), probs, keys)
    w = whiteness(a.test_root, probs, cur)
    skip = set()
    for item in a.exclude:
        path, name = item.rsplit(":", 1)
        skip |= {(k, int(i)) for k, i, *_ in json.load(open(path))[name]}
    w = {u: v for u, v in w.items() if u not in skip}
    lo = -1.0 if a.band_lo is None else a.band_lo
    low = [(k, i, round(v, 1)) for (k, i), v in sorted(w.items()) if lo <= v < a.min_white]
    keep = {"all": lambda t: True, "twin": lambda t: t, "bare": lambda t: not t}[a.drop_which]
    drop = [[k, i, v] for k, i, v in low if keep(cur[(k, i)][1])]
    how = (f"python src/white_dot_lists.py --sub {a.sub} --min-white {a.min_white} --drop-which {a.drop_which}"
           + (f" --band-lo {a.band_lo}" if a.band_lo is not None else "")
           + "".join(f" --exclude {e}" for e in a.exclude))
    json.dump({"_how": how, "drop": drop, "add": []}, open(a.out, "w"), indent=0)
    if a.lists_out:
        lists = {"_how": how, "low_twin": [[k, i] for k, i, _ in low if cur[(k, i)][1]],
                 "low_bare": [[k, i] for k, i, _ in low if not cur[(k, i)][1]]}
        if a.band_lo is not None:
            high = [(k, i) for (k, i), v in sorted(w.items()) if v >= a.min_white]
            lists["high_twin"] = [[k, i] for k, i in high if cur[(k, i)][1]]
            lists["high_bare"] = [[k, i] for k, i in high if not cur[(k, i)][1]]
        json.dump(lists, open(a.lists_out, "w"), indent=0)
    print(f"{len(w)} flags, {len(low)} in [{lo}, {a.min_white}) (twin: {sum(cur[(k, i)][1] for k, i, _ in low)}), "
          f"{len(drop)} in the drop list")


if __name__ == "__main__":
    main()
