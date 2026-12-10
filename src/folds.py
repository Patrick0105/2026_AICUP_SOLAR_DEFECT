"""Balanced scene-grouped cross-validation folds."""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ANOMALY_LABELS = ("crack", "hotspot")


def anomaly_flags(root, ids):
    flags = {}
    for iid in ids:
        hit = False
        for mod in ("EO", "IR"):
            p = os.path.join(root, mod, "label", f"{iid}.json")
            if os.path.exists(p):
                hit = hit or any(s["label"] in ANOMALY_LABELS
                                 for s in json.load(open(p))["shapes"])
        flags[iid] = hit
    return flags


def assign(groups, flags, n_folds=5, seed=0, tol=0.04, rounds=4000):
    members = defaultdict(list)
    for iid, g in groups.items():
        members[g].append(iid)

    rng = np.random.RandomState(seed)
    order = sorted(members, key=lambda g: (-len(members[g]), rng.rand()))

    total = len(groups)
    overall = float(np.mean([flags[i] for i in groups])) if total else 0.0
    target = total / n_folds
    slack = tol * target

    n_img = [0] * n_folds
    n_anom = [0] * n_folds
    fold_of = {}
    for g in order:
        ids = members[g]
        f = min(range(n_folds), key=lambda f: n_img[f])
        fold_of[g] = f
        n_img[f] += len(ids)
        n_anom[f] += sum(flags[i] for i in ids)

    def imbalance():
        return sum(abs(n_anom[f] / n_img[f] - overall) for f in range(n_folds) if n_img[f])

    gs = list(members)
    size = {g: len(members[g]) for g in gs}
    anom = {g: sum(flags[i] for i in members[g]) for g in gs}
    cur = imbalance()

    for _ in range(rounds):
        a, b = rng.choice(len(gs), 2, replace=False)
        ga, gb = gs[a], gs[b]
        fa, fb = fold_of[ga], fold_of[gb]
        if fa == fb:
            continue
        d_img = size[gb] - size[ga]
        if abs(n_img[fa] + d_img - target) > slack or abs(n_img[fb] - d_img - target) > slack:
            continue
        n_img[fa] += d_img
        n_img[fb] -= d_img
        n_anom[fa] += anom[gb] - anom[ga]
        n_anom[fb] += anom[ga] - anom[gb]
        new = imbalance()
        if new < cur:
            fold_of[ga], fold_of[gb] = fb, fa
            cur = new
        else:
            n_img[fa] -= d_img
            n_img[fb] += d_img
            n_anom[fa] -= anom[gb] - anom[ga]
            n_anom[fb] -= anom[ga] - anom[gb]

    return {iid: fold_of[groups[iid]] for iid in groups}


def summarise(folds, groups, flags, n_folds=5):
    rows = []
    for f in range(n_folds):
        ids = [i for i, x in folds.items() if x == f]
        gs = {groups[i] for i in ids}
        na = sum(flags[i] for i in ids)
        rows.append((f, len(gs), len(ids), len(ids) / len(folds), na / max(len(ids), 1)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--groups", default="outputs/scene_groups.json")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=0.04)
    ap.add_argument("--out", default="outputs/folds.json")
    args = ap.parse_args()

    groups = json.load(open(args.groups))
    flags = anomaly_flags(args.root, list(groups))
    folds = assign(groups, flags, args.n_folds, args.seed, args.tol)

    print(f"{'fold':>4s} {'groups':>7s} {'images':>7s} {'share':>7s} {'anomalous':>10s}")
    for f, ng, ni, share, ar in summarise(folds, groups, flags, args.n_folds):
        print(f"{f:4d} {ng:7d} {ni:7d} {share:6.1%} {ar:9.0%}")
    print(f"\noverall anomalous: {np.mean(list(flags.values())):.0%}")

    json.dump(folds, open(args.out, "w"))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
