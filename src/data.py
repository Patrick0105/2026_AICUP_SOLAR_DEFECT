"""Load ground truth and submission files into the structures used by the metric."""
from __future__ import annotations

import glob
import json
import os

from metric import to_polygon

MODALITIES = ("EO", "IR")


def submission_key(split, modality, image_id):
    return f"{split}/{modality}/image/{image_id}.jpg"


def load_gt(root, split="train", ids=None):
    out = {}
    for mod in MODALITIES:
        for p in sorted(glob.glob(os.path.join(root, mod, "label", "*.json"))):
            iid = os.path.basename(p)[:-5]
            if ids is not None and iid not in ids:
                continue
            shapes = []
            for s in json.load(open(p))["shapes"]:
                poly = to_polygon(s["points"])
                if poly is None:
                    continue
                shapes.append({
                    "label": s["label"],
                    "poly": poly,
                    "points": s["points"],
                    "reason": s.get("reason"),
                })
            out[submission_key(split, mod, iid)] = shapes
    return out


def load_predictions(path, keys=None):
    data = json.load(open(path, encoding="utf-8"))
    out = {}
    for k, objs in data.items():
        if keys is not None and k not in keys:
            continue
        shapes = []
        for o in objs:
            poly = to_polygon(o.get("points", []))
            if poly is None:
                continue
            shapes.append({
                "label": o.get("label"),
                "poly": poly,
                "points": o.get("points"),
                "reason": o.get("reason"),
            })
        out[k] = shapes
    return out


def image_meta(root, split="train"):
    out = {}
    for mod in MODALITIES:
        for p in sorted(glob.glob(os.path.join(root, mod, "label", "*.json"))):
            d = json.load(open(p))
            iid = os.path.basename(p)[:-5]
            out[submission_key(split, mod, iid)] = (d["imageWidth"], d["imageHeight"])
    return out


FOLDS_PATH = "outputs/folds.json"


def load_folds(groups, n_folds=5, path=FOLDS_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing -- run `python src/folds.py` first")
    return json.load(open(path))


def ids_for_fold(groups, fold, n_folds=5, seed=0, path=FOLDS_PATH):
    folds = load_folds(groups, n_folds, path)
    val = {i for i, f in folds.items() if f == fold}
    train = {i for i in folds if i not in val}
    return train, val
