"""How much each new-site module stands out from the other modules of its frame."""
from __future__ import annotations

import argparse
import collections

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="outputs/ir/module_embed_new.npz")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="outputs/ir/module_rarity_new.npz")
    args = ap.parse_args()
    Z = np.load(args.emb)
    keys, idx, E = Z["keys"], Z["idx"], Z["emb"]
    frames = collections.defaultdict(list)
    for j, k in enumerate(keys):
        frames[k].append(j)
    knn = np.zeros(len(E), np.float32)
    for js in frames.values():
        X = E[js]
        D = np.linalg.norm(X[:, None] - X[None], axis=2)
        np.fill_diagonal(D, np.inf)
        kk = min(args.k, len(js) - 1)
        knn[js] = np.sort(D, 1)[:, :kk].mean(1) if kk > 0 else 0.0
    rank = (np.argsort(np.argsort(knn)) / max(len(knn) - 1, 1)).astype(np.float32)
    np.savez_compressed(args.out, keys=keys, idx=idx, knn5=knn, rank=rank)
    print(f"{len(knn)} modules in {len(frames)} frames -> {args.out}")


if __name__ == "__main__":
    main()
