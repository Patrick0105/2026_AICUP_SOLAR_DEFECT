"""Drop list from the module hotspot reranker ensemble."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from shapely.geometry import Polygon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="b,n,c,Lc,Ln")
    ap.add_argument("--scores", default="outputs/ir/hot_rerank/scores_{}_h-1.json")
    ap.add_argument("--submission", default="outputs/BEST_submission.json")
    ap.add_argument("--modules", default="outputs/ir/hot_cls_test.json")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--keep-rate", type=float, default=0.65)
    ap.add_argument("--add", type=int, default=0)
    ap.add_argument("--add-max-rate", type=float, default=0.13)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from hot_ctx_probe import measured_groups
    tags = a.tags.split(",")
    S = {t: {(k, int(i)): x for k, i, x in json.load(open(a.scores.format(t)))["test"]} for t in tags}
    keys = sorted({k for k, _ in S[tags[0]]})
    sub = json.load(open(a.submission)); mods = json.load(open(a.modules))["frames"]
    marks = set()
    for k in keys:
        mp = [Polygon(m["points"]) for m in mods[k]]
        for o in sub.get(k, []):
            if o["label"] == "hotspot":
                p = Polygon(o["points"]); io = [p.intersection(m).area / p.union(m).area for m in mp]
                if max(io) > 0.5:
                    marks.add((k, int(np.argmax(io))))
    marks = sorted(marks)
    rank = np.mean([np.argsort(np.argsort([S[t][m] for m in marks])) / (len(marks) - 1) for t in tags], 0)
    keep = set()
    for name, mem, rate in measured_groups():
        if rate >= a.keep_rate:
            keep |= {tuple(x) for x in mem}
    order = [j for j in np.argsort(rank, kind="stable") if marks[j] not in keep]
    drop = [[marks[j][0], marks[j][1], round(float(rank[j]), 4)] for j in order[:a.n]]
    skipped = sum(1 for j in np.argsort(rank, kind="stable")[:a.n + 50] if marks[j] in keep)
    add = []
    if a.add:
        ms = set(marks); un = sorted(m for m in S[tags[0]] if m not in ms)
        ru = np.mean([np.argsort(np.argsort([S[t][m] for m in un])) / (len(un) - 1) for t in tags], 0)
        low = set()
        for name, mem, rate in measured_groups():
            if rate <= a.add_max_rate:
                low |= {tuple(x) for x in mem}
        order_u = [j for j in np.argsort(-ru, kind="stable") if un[j] not in low]
        add = [[un[j][0], un[j][1], round(float(ru[j]), 4)] for j in order_u[:a.add]]
    how = (f"src/rerank_drop_list.py: rank average of src/hot_rerank.py scores {tags} over the {len(marks)} new-site marks "
           f"of {a.submission}; the {a.n} lowest, marks of measured groups at >= {a.keep_rate} left out")
    if a.add:
        how += (f"; add: the {a.add} highest of the {len(un)} unmarked modules (their own rank average), modules of measured "
                f"groups at <= {a.add_max_rate} left out")
    out = {"_how": how, "drop": drop, "add": add}
    json.dump(out, open(a.out, "w"))
    fr = len({d[0] for d in drop})
    if drop:
        print(f"{len(marks)} marks; {len(drop)} dropped in {fr} frames (rank <= {drop[-1][2]:.4f}); {skipped} high-rate marks skipped near the tail -> {a.out}")
    if add:
        print(f"{len(add)} unmarked modules to add in {len({x[0] for x in add})} frames (rank >= {add[-1][2]:.4f}) -> {a.out}")


if __name__ == "__main__":
    main()
