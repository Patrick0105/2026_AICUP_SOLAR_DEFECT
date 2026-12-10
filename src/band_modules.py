"""Old-site bypass-diode hotspot detector: one or two cell strings uniformly warmer."""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os

import cv2
import numpy as np


def order(q):
    q = np.array(q, np.float32)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q[:, 0] + q[:, 1])), axis=0)


def rectify(img, pts, size=48):
    pts = np.array(pts, np.float32)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts))
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(order(pts), dst), (size, size),
                               flags=cv2.INTER_AREA).astype(np.float32)


def step_feature(c, guard=2, lo=0.2, hi=0.8):
    w = c.shape[1]
    col = np.median(c, axis=0)
    best = None
    for b in range(int(round(lo * w)), int(round(hi * w)) + 1):
        left, right = col[guard:b - guard], col[b + guard:w - guard]
        if len(left) < 4 or len(right) < 4:
            continue
        ml, mr = float(np.median(left)), float(np.median(right))
        flat = float(np.percentile(left, 90) - np.percentile(left, 10) + np.percentile(right, 90) - np.percentile(right, 10))
        s = abs(mr - ml) - flat
        if best is None or s > best[0]:
            best = (s, b, ml, mr)
    s, b, ml, mr = best
    con = abs(mr - ml)
    hot, cold = (slice(b + guard, w - guard), slice(guard, b - guard))
    if ml > mr:
        hot, cold = cold, hot
    d = c[:, hot].mean(1) - c[:, cold].mean(1)
    med = float(np.median(d))
    jump = abs(float(col[min(w - 1, b + 2)] - col[max(0, b - 3)]))
    return {"score": float(s), "uni": float(np.percentile(d, 15) / med) if med > 1e-6 else 0.0,
            "sharp": float(jump / con) if con > 1e-6 else 0.0, "pos": float(b / w)}


def band_feature(img, pts, margin=4):
    c = rectify(img, pts)[margin:-margin, margin:-margin]
    a, b = step_feature(c), step_feature(c.T)
    a["axis"], b["axis"] = 0, 1
    return max((a, b), key=lambda r: r["score"] if (r["uni"] > 0.5 and r["sharp"] > 0.5) else r["score"] - 1000)


def is_band(r, score, uni, sharp):
    return r["score"] > score and r["uni"] > uni and r["sharp"] > sharp


def train_table(a):
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(a.groups))}
    hits = collections.Counter()
    n = pos = 0
    for f in sorted(glob.glob(os.path.join(a.train_root, "IR", "label", "*.json"))):
        fid = os.path.basename(f)[:-5]
        img = cv2.imread(os.path.join(a.train_root, "IR", "image", fid + ".jpg"), cv2.IMREAD_GRAYSCALE)
        for s in json.load(open(f))["shapes"]:
            pts = np.array(s["points"], np.float32)
            if s["label"] not in ("solar_panel", "hotspot") or len(pts) < 4 or cv2.contourArea(pts) < a.min_area:
                continue
            n += 1
            pos += s["label"] == "hotspot" and grp.get(fid) == "G03"
            if is_band(band_feature(img, pts), a.score, a.uni, a.sharp):
                hits[(grp.get(fid, "?"), s["label"])] += 1
    print(f"{n} training IR modules, {pos} G03 hotspots; detections (score > {a.score}, uni > {a.uni}, sharp > {a.sharp}): "
          f"{sum(hits.values())} = {dict(sorted(hits.items()))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default="outputs/ir/hot_cls_test.json", help="module quads and classifier scores")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--site", default="old")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--score", type=float, default=30.0)
    ap.add_argument("--loose", type=float, default=20.0, help="score that is enough where the classifier score >= --floor")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--uni", type=float, default=0.6)
    ap.add_argument("--sharp", type=float, default=0.6)
    ap.add_argument("--min-area", type=float, default=400.0)
    ap.add_argument("--train", action="store_true", help="print the detections on the labelled training modules and stop")
    ap.add_argument("--train-root", default="9_16_train_set/train")
    ap.add_argument("--groups", default="SolarDefectDataset_supplement/train_groups.csv")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.train:
        return train_table(a)
    probs = json.load(open(a.probs))["frames"]
    site = json.load(open(a.sites))
    views = []
    for k in sorted(probs):
        if site[os.path.basename(k)] != a.site:
            continue
        img = cv2.imread(os.path.join(a.test_root, k), cv2.IMREAD_GRAYSCALE)
        for i, o in enumerate(probs[k]):
            pts = np.array(o["points"], np.float32)
            if cv2.contourArea(pts) < a.min_area:
                continue
            r = band_feature(img, pts)
            if is_band(r, a.score, a.uni, a.sharp) or (o["p"] >= a.floor and is_band(r, a.loose, a.uni, a.sharp)):
                views.append({"k": k, "i": i, "p": round(float(o["p"]), 4), **{n: round(v, 4) if isinstance(v, float) else v for n, v in r.items()}})
    json.dump({"_how": f"python src/band_modules.py (site {a.site}, score {a.score}, loose {a.loose} with p >= {a.floor}, "
                       f"uni {a.uni}, sharp {a.sharp})",
               "views": views, "add": [[v["k"], v["i"]] for v in views]}, open(a.out, "w"), indent=1)
    print(f"{len(views)} band views in {len({v['k'] for v in views})} {a.site}-site frames "
          f"({sum(v['p'] < 0.47 for v in views)} below the classifier threshold 0.47) -> {a.out}")
    for v in views:
        print(f"  {os.path.basename(v['k'])[5:8]}#{v['i']:<3d} score {v['score']:5.1f} uni {v['uni']:.2f} sharp {v['sharp']:.2f} "
              f"pos {v['pos']:.2f} p {v['p']:.2f}")


if __name__ == "__main__":
    main()
