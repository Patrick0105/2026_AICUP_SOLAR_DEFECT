"""Pseudo-labelled IR test frames for cross-fitted self-training."""
from __future__ import annotations

import argparse
import json
import os
import random

import cv2
from shapely.geometry import Polygon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="outputs/BEST_submission.json")
    ap.add_argument("--sites-file", default="outputs/ir/sites.json")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--site", choices=("old", "new"), required=True)
    ap.add_argument("--names", default="a,b", help="the two half names")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="pseudo")
    ap.add_argument("--classes", action="store_true", help="class 1 for modules flagged hotspot, 0 for the rest (two-class self-training)")
    ap.add_argument("--halves-from", default="", help="reuse the frame lists <dir>/<name>.txt instead of a new random split")
    ap.add_argument("--twin-iou", type=float, default=0.0, help="drop a hotspot polygon over this IoU with a solar_panel one "
                                                                "(0: keep both, as rounds 1-2 did)")
    a = ap.parse_args()
    sub, site = json.load(open(a.sub)), json.load(open(a.sites_file))
    names = a.names.split(",")
    assert len(names) == 2
    keys = sorted(k for k in sub if "/IR/" in k and site[os.path.basename(k)] == a.site)
    if a.halves_from:
        halves = {h: sorted(f"test/IR/image/{s}.jpg" for s in open(os.path.join(a.halves_from, f"{h}.txt")).read().split()) for h in names}
    else:
        random.Random(a.seed).shuffle(keys)
        halves = {names[0]: sorted(keys[: len(keys) // 2]), names[1]: sorted(keys[len(keys) // 2:])}
    for h, ks in halves.items():
        os.makedirs(os.path.join(a.out, h), exist_ok=True)
        stems = []
        n_poly = n_twin = 0
        for k in ks:
            stem = os.path.basename(k).rsplit(".", 1)[0]
            img = cv2.imread(os.path.join(a.test_root, k), cv2.IMREAD_GRAYSCALE)
            H, W = img.shape
            hot = {json.dumps(o["points"]) for o in sub[k] if o["label"] == "hotspot"}
            solar = [Polygon(o["points"]).buffer(0) for o in sub[k] if o["label"] == "solar_panel" and len(o["points"]) >= 3]
            seen, lines = set(), []
            for o in sub[k]:
                if o["label"] not in ("solar_panel", "hotspot") or len(o["points"]) < 3:
                    continue
                key = json.dumps(o["points"])
                if key in seen:
                    continue
                seen.add(key)
                if a.twin_iou and o["label"] == "hotspot" and key not in {json.dumps(x["points"]) for x in sub[k] if x["label"] == "solar_panel"}:
                    q = Polygon(o["points"]).buffer(0)
                    ious = [q.intersection(t).area / max(q.union(t).area, 1e-9) for t in solar if q.intersects(t)]
                    if ious and max(ious) > a.twin_iou:
                        n_twin += 1
                        continue
                cls = int(key in hot) if a.classes else 0
                lines.append(f"{cls} " + " ".join(f"{min(max(x / W, 0), 1):.6f} {min(max(y / H, 0), 1):.6f}" for x, y in o["points"]))
            open(os.path.join(a.out, h, stem + ".txt"), "w").write("\n".join(lines) + ("\n" if lines else ""))
            stems.append(stem)
            n_poly += len(lines)
        open(os.path.join(a.out, h + ".txt"), "w").write("\n".join(stems) + "\n")
        print(f"half {h}: {len(stems)} {a.site}-site IR frames, {n_poly} module polygons"
              + (f" ({n_twin} hotspot twins dropped)" if a.twin_iou else "") + f" -> {os.path.join(a.out, h)}")


if __name__ == "__main__":
    main()
