"""Map mirrored test-time predictions back onto the plain prediction and average them."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from kit_tiou import match_outlines, poly


def quads_of(v):
    return (v.get("quads", []) if isinstance(v, dict) else v) or []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plain", required=True)
    ap.add_argument("--flips", required=True, help="comma list of mirrored raw dumps of the same model")
    ap.add_argument("--sites-file", default="outputs/ir/sites.json")
    ap.add_argument("--suffix", default="_al")
    ap.add_argument("--size", action="store_true",
                    help="also remove the dump's size bias (trimmed mean area ratio, per site): scale passes")
    args = ap.parse_args()
    site = json.load(open(args.sites_file))
    P = json.load(open(args.plain))

    def trimmed(d):
        lo, hi = np.percentile(d, 10, 0), np.percentile(d, 90, 0)
        return np.array([d[(d[:, j] >= lo[j]) & (d[:, j] <= hi[j]), j].mean() for j in range(d.shape[1])])

    for path in args.flips.split(","):
        F = json.load(open(path))
        off, size = {}, {}
        for s in ("new", "old"):
            d, r = [], []
            for k in P:
                if k not in F or site.get(os.path.basename(k)) != s:
                    continue
                a, b = quads_of(P[k]), quads_of(F[k])
                for p, q in zip(a, match_outlines(a, b, 0.7, "swap")):
                    if q is not None:
                        d.append(np.float64(q).mean(0) - np.float64(p).mean(0))
                        r.append([np.sqrt(poly(q).area / max(poly(p).area, 1e-9))])
            off[s] = trimmed(np.array(d)) if d else np.zeros(2)
            size[s] = float(trimmed(np.array(r))[0]) if r and args.size else 1.0
        out = {}
        for k, v in F.items():
            s = site.get(os.path.basename(k))
            dx, dy = off.get(s, np.zeros(2))
            f = size.get(s, 1.0)

            def sh(q):
                if f == 1.0:
                    return [[round(x - dx, 2), round(y - dy, 2)] for x, y in q]
                c = np.float64(q).mean(0)
                return [[round(c[0] + (x - c[0]) / f - dx, 2), round(c[1] + (y - c[1]) / f - dy, 2)] for x, y in q]
            if isinstance(v, dict):
                out[k] = {kk: ([sh(q) for q in vv] if kk in ("quads", "quads4") else vv) for kk, vv in v.items()}
            else:
                out[k] = [sh(q) for q in v]
        dst = path.replace(".json", f"{args.suffix}.json")
        json.dump(out, open(dst, "w"))
        print(f"{os.path.basename(path)}: offset new {np.round(off['new'], 3)}, old {np.round(off['old'], 3)}, "
              f"size new x{size['new']:.4f}, old x{size['old']:.4f} removed -> {dst}", flush=True)


if __name__ == "__main__":
    main()
