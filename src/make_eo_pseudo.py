"""Pseudo-labelled native-resolution EO tiles of the new-site test frames (cross-fitted self-training)."""
from __future__ import annotations

import argparse
import json
import os

import cv2
from shapely.geometry import Polygon, box

XS, Y0, T = (0, 448, 896), 28, 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="outputs/BEST_submission.json")
    ap.add_argument("--halves", default="pseudo")
    ap.add_argument("--out", default="pseudo_eo")
    ap.add_argument("--min-area", type=float, default=64.0, help="px^2 of a clipped polygon to keep it")
    ap.add_argument("--names", default="a,b", help="the two halves (<halves>/<name>.txt)")
    a = ap.parse_args()
    sub = json.load(open(a.sub))
    names = a.names.split(",")
    half = {s: h for h in names for s in open(os.path.join(a.halves, f"{h}.txt")).read().split()}
    n = {h: [0, 0] for h in names}
    for h in names:
        for d in ("images", "labels"):
            os.makedirs(os.path.join(a.out, h, d), exist_ok=True)
    for stem, h in sorted(half.items()):
        k = f"test/EO/image/{stem}.jpg"
        if k not in sub:
            continue
        img = cv2.imread(os.path.join("9_30_test_set", k))
        polys = [Polygon(o["points"]).buffer(0) for o in sub[k] if o["label"] in ("solar_panel", "crack") and len(o["points"]) >= 3]
        for x0 in XS:
            tile = box(x0, Y0, x0 + T, Y0 + T)
            lines = []
            for p in polys:
                c = p.intersection(tile)
                if c.is_empty or c.area < a.min_area:
                    continue
                c = max(getattr(c, "geoms", [c]), key=lambda g: g.area)
                pts = list(c.exterior.coords)[:-1]
                lines.append("0 " + " ".join(f"{min(max((x - x0) / T, 0), 1):.6f} {min(max((y - Y0) / T, 0), 1):.6f}" for x, y in pts))
            name = f"pseudo_{stem}_x{x0}"
            cv2.imwrite(os.path.join(a.out, h, "images", name + ".jpg"), img[Y0:Y0 + T, x0:x0 + T], [cv2.IMWRITE_JPEG_QUALITY, 95])
            open(os.path.join(a.out, h, "labels", name + ".txt"), "w").write("\n".join(lines) + ("\n" if lines else ""))
            n[h][0] += 1; n[h][1] += len(lines)
    print("tiles, polygons:", n, "->", a.out)


if __name__ == "__main__":
    main()
