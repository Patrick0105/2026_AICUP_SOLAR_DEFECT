"""Tag each test scene as the training-like (old) site or the new site."""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

COLOUR_THR = 3.0


def channel_spread(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    return float(np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean())


def load(path="outputs/test_domain.json"):
    return json.load(open(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-root", default="9_30_test_set/test")
    ap.add_argument("--out", default="outputs/test_domain.json")
    args = ap.parse_args()
    out = {}
    for p in sorted(glob.glob(os.path.join(args.test_root, "IR", "image", "*.jpg"))):
        out[os.path.basename(p)[:-4]] = "new" if channel_spread(p) > COLOUR_THR else "old"
    json.dump(out, open(args.out, "w"), indent=0)
    vals = list(out.values())
    print(f"{vals.count('new')} new-site / {vals.count('old')} training-like scenes -> {args.out}")


if __name__ == "__main__":
    main()
