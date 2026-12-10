"""Score a module embedding by its within-frame rarity on grouped measurements."""
from __future__ import annotations

import argparse
import collections
import json

import numpy as np


def rarity_rank(E, keys, k=5):
    frames = collections.defaultdict(list)
    for j, key in enumerate(keys):
        frames[key].append(j)
    r = np.zeros(len(E), np.float32)
    for js in frames.values():
        X = E[js]
        D = np.linalg.norm(X[:, None] - X[None], axis=2)
        np.fill_diagonal(D, np.inf)
        kk = min(k, len(js) - 1)
        r[js] = np.sort(D, 1)[:, :kk].mean(1) if kk > 0 else 0.0
    return np.argsort(np.argsort(r)) / max(len(r) - 1, 1)


def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    x = np.concatenate([a, b]); rk = np.argsort(np.argsort(x)) + 1
    return float((rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("embeddings", nargs="+")
    ap.add_argument("--dots-old-config", default="outputs/ir/dots_new.json")
    ap.add_argument("--dots", default="outputs/ir/dots_new_1017c.json")
    ap.add_argument("--flags", default="outputs/ir/flags_1017c.json")
    args = ap.parse_args()
    d16 = json.load(open(args.dots_old_config)); d17 = json.load(open(args.dots))
    flags = [f for f in json.load(open(args.flags)) if f["site"] == "new"]
    junk = [(r["key"], r["i"]) for r in d16 if r["tier"] is not None and r["tier"] >= 3
            and 0.3 <= r["cx"] < 0.7 and r["cy"] >= 0.8]
    junk += [(r["key"], r["i"]) for r in d17 if r["cy"] < 0.2 and r["cx"] < 0.7]
    good = [(r["key"], r["i"]) for r in d17 if r["tier"] == 8 and r["cx"] >= 0.7]
    good += [(f["key"], f["i"]) for f in flags if f["prio"] and f["prio"][0] in (1, 3)]
    flagged = [(f["key"], f["i"]) for f in flags]
    for path in args.embeddings:
        Z = np.load(path)
        keys = [str(k) for k in Z["keys"]]
        pos = {(k, int(i)): j for j, (k, i) in enumerate(zip(keys, Z["idx"]))}
        rank = rarity_rank(Z["emb"], keys)
        g = [rank[pos[x]] for x in good if x in pos]; b = [rank[pos[x]] for x in junk if x in pos]
        fl = np.array([rank[pos[x]] for x in flagged if x in pos])
        print(f"best AUC good-vs-junk {auc(g, b):.3f} | junk mean pct {np.mean(b):.2f} good {np.mean(g):.2f} | "
              f"flags below 0.5: {int((fl < 0.5).sum())} | {path}", flush=True)


if __name__ == "__main__":
    main()
