"""Ensemble of retrained hotspot classifiers and the resulting old-site candidate list."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True)
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--old", default="outputs/ir/hot_cls_test.json")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    site = json.load(open(args.sites))
    old = json.load(open(args.old))["frames"]
    keys = sorted(k for k in old if "/IR/" in k and site[os.path.basename(k)] == "old")
    ids = [(k, i) for k in keys for i in range(len(old[k]))]
    p_old = np.array([old[k][i]["p"] for k, i in ids])
    ps = []
    for v in args.variants.split(","):
        T = json.load(open(f"outputs/ir/hot_cls_v2_{v}_test.json"))["frames"]
        O = json.load(open(f"outputs/ir/hot_cls_v2_{v}_oof.json"))
        ps.append(np.array([T[k][i]["p"] for k, i in ids]))
        print(f"variant {v}: training scene-group out-of-fold AUC {O['auc']:.4f}, best F1 {O['best_f1']:.3f}; "
              f"old-site modules >= 0.47: {(ps[-1] >= 0.47).sum()}", flush=True)
    p = np.mean(ps, 0)
    known = p_old >= 0.47
    band = (p_old >= 0.05) & (p_old < 0.47)
    order = np.argsort(-p)
    top_known = known[order[:55]].mean()
    new = [j for j in order if not known[j] and not band[j]][:args.top]
    print(f"ensemble: of its top 55 old-site modules, {top_known:.0%} are the original 55 (p >= 0.47, ~46% hotspot); "
          f"rank of the original 55: median {np.median(np.where(known[order])[0]):.0f}", flush=True)
    print(f"old-site candidates best: {len(new)} new modules outside the original 55 and the ~0% band, "
          f"ensemble p {p[new].min():.3f}-{p[new].max():.3f} (original p median {np.median(p_old[new]):.3f})", flush=True)
    json.dump({"variants": args.variants.split(","), "p": {f"{k}|{i}": round(float(x), 5) for (k, i), x in zip(ids, p)},
               "cand": [[*ids[j], round(float(p[j]), 5)] for j in new]}, open(args.out, "w"))
    print("->", args.out, flush=True)


if __name__ == "__main__":
    main()
