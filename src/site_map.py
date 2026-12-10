"""Map every test image to the old or the new site."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_domain import channel_spread


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-root", default="9_30_test_set/test")
    ap.add_argument("--test-images", default="9_30_test_set/test_images.csv")
    ap.add_argument("--threshold", type=float, default=3.0)
    ap.add_argument("--out", default="outputs/ir/sites.json")
    args = ap.parse_args()
    keys = [r["filename"] for r in csv.DictReader(open(args.test_images))]
    site = {}
    for k in keys:
        if "/IR/" in k:
            p = os.path.join(args.test_root, k.split("/", 1)[1])
            site[os.path.basename(k)] = "new" if channel_spread(p) > args.threshold else "old"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(site, open(args.out, "w"), indent=0, sort_keys=True)
    print(f"{sum(v == 'new' for v in site.values())} new-site and {sum(v == 'old' for v in site.values())} "
          f"old-site IR frames -> {args.out}")


if __name__ == "__main__":
    main()
