"""Root-cause text of a crack box from the training crack family it is closest to."""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os

import cv2
import numpy as np


def thumb(img, size=(48, 36)):
    t = cv2.resize(img, size, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-6)


def order(q):
    q = np.array(q, np.float32)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q[:, 0] + q[:, 1])), axis=0)


def crop(img, pts, size=(48, 80)):
    pts = np.array(pts, np.float32)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts))
    q = order(pts)
    if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[3] - q[0]):
        q = np.roll(q, -1, axis=0)
    w, h = size
    m = cv2.getPerspectiveTransform(q, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32))
    c = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_AREA).astype(np.float32)
    out = []
    for v in (c, c[::-1, ::-1]):
        v = v.ravel() - v.mean()
        out.append(v / (np.linalg.norm(v) + 1e-6))
    return out


def top3(scores):
    return float(np.sort(scores)[-3:].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="a submission whose crack boxes are classified")
    ap.add_argument("--train-root", default="9_16_train_set/train")
    ap.add_argument("--groups", default="SolarDefectDataset_supplement/train_groups.csv")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--default", default="", help="the crack sentence of the config; read from the submission if empty")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    group = {r["frame_id"]: r["group"] for r in csv.DictReader(open(a.groups))}
    sub = json.load(open(a.sub, encoding="utf-8"))
    default = a.default or collections.Counter(o["reason"] for v in sub.values() for o in v if o["label"] == "crack").most_common(1)[0][0]
    sentences = collections.defaultdict(collections.Counter)
    crops, frames = collections.defaultdict(list), collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.train_root, "EO", "label", "*.json"))):
        fid = os.path.basename(f)[:-5]
        cracks = [s for s in json.load(open(f))["shapes"] if s["label"] == "crack"]
        if not cracks:
            continue
        img = cv2.imread(os.path.join(a.train_root, "EO", "image", fid + ".jpg"), cv2.IMREAD_GRAYSCALE)
        frames[group[fid]].append(thumb(img))
        for s in cracks:
            sentences[group[fid]][s["reason"]] += 1
            crops[group[fid]].append(crop(img, s["points"])[0])
    fams = sorted(sentences)
    text = {g: default if default in sentences[g] else sorted(sentences[g].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            for g in fams}
    for g in fams:
        print(f"{g}: {sum(sentences[g].values())} training cracks in {len(frames[g])} frames, {len(sentences[g])} sentences -> {text[g]}")
    crops = {g: np.stack(v) for g, v in crops.items()}
    frames = {g: np.stack(v) for g, v in frames.items()}
    out, boxes = {}, []
    for k in sorted(sub):
        cracks = [o for o in sub[k] if o["label"] == "crack"]
        if not cracks:
            continue
        img = cv2.imread(os.path.join(a.test_root, k), cv2.IMREAD_GRAYSCALE)
        t = thumb(img)
        votes = []
        for o in cracks:
            vs = crop(img, o["points"])
            score = {g: max(top3(crops[g] @ v) for v in vs) + top3(frames[g] @ t) for g in fams}
            best = max(fams, key=lambda g: score[g])
            margin = score[best] - sorted(score.values())[-2]
            votes.append(best)
            boxes.append({"frame": k, "family": best, "margin": round(margin, 4), "scores": {g: round(v, 4) for g, v in score.items()}})
        best = collections.Counter(votes).most_common(1)[0][0]
        if text[best] != default:
            out[k] = {"reason": text[best], "family": best}
    json.dump({"_how": f"python src/crack_reason_groups.py --sub {a.sub}", "default": default, "families": text,
               "frames": out, "boxes": boxes}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"{len(boxes)} crack boxes: {dict(collections.Counter(b['family'] for b in boxes))}; smallest margin "
          f"{min(b['margin'] for b in boxes):.3f}; {len(out)} frames take another family's sentence -> {a.out}")


if __name__ == "__main__":
    main()
