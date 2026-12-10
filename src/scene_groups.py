"""Scene groups from near-duplicate images (for leakage-free folds)."""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

HASH_SIDE = 16
DEFAULT_THR = 10


def dhash(path, side=HASH_SIDE):
    im = Image.open(path).convert("L").resize((side + 1, side), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def hamming_matrix(hashes):
    H = np.asarray(hashes)
    D = (H[:, None, :] != H[None, :, :]).sum(2)
    np.fill_diagonal(D, H.shape[1] + 1)
    return D


def connected_components(adj):
    n = adj.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in zip(*np.where(np.triu(adj, 1))):
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
    roots = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(n)]


def build(root, thr=DEFAULT_THR):
    ids = [os.path.basename(p)[:-4] for p in sorted(glob.glob(os.path.join(root, "IR/image/*.jpg")))]
    adj = None
    for mod in ("IR", "EO"):
        D = hamming_matrix([dhash(os.path.join(root, mod, "image", f"{i}.jpg")) for i in ids])
        adj = (D <= thr) if adj is None else (adj | (D <= thr))
    return dict(zip(ids, connected_components(adj)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--thr", type=int, default=DEFAULT_THR)
    ap.add_argument("--out", default="outputs/scene_groups.json")
    args = ap.parse_args()

    groups = build(args.root, args.thr)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(groups, open(args.out, "w"))
    print(f"{len(groups)} images -> {len(set(groups.values()))} scene groups (thr={args.thr}) -> {args.out}")


if __name__ == "__main__":
    main()
