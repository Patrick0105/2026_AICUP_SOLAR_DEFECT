"""Training targets and augmentation for the U-Net segmentation model."""
from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ANOMALY_LABELS = ("crack", "hotspot")
ERODE_FRAC = 0.12
ERODE_MIN = 1
TARGET_SIDE = 60.0
SCALE_JITTER = (0.85, 1.35)
MIN_SCALE, MAX_SCALE = 0.85, 3.0


def _quad_short_side(pts):
    rect = cv2.minAreaRect(np.asarray(pts, dtype=np.float32))
    return float(min(rect[1]))


def build_targets(shapes, h, w):
    fg = np.zeros((h, w), np.uint8)
    inner = np.zeros((h, w), np.uint8)
    anom = np.zeros((h, w), np.uint8)

    for s in shapes:
        pts = np.asarray(s["points"], dtype=np.float64)
        if len(pts) < 3:
            continue
        r = max(ERODE_MIN, int(round(ERODE_FRAC * _quad_short_side(s["points"]))))
        pad = r + 2
        x0 = int(np.clip(np.floor(pts[:, 0].min()) - pad, 0, w))
        y0 = int(np.clip(np.floor(pts[:, 1].min()) - pad, 0, h))
        x1 = int(np.clip(np.ceil(pts[:, 0].max()) + pad, 0, w))
        y1 = int(np.clip(np.ceil(pts[:, 1].max()) + pad, 0, h))
        if x1 <= x0 or y1 <= y0:
            continue

        local = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(local, [(pts - [x0, y0]).astype(np.int32)], 1)
        if not local.any():
            continue

        view_fg = fg[y0:y1, x0:x1]
        np.bitwise_or(view_fg, local, out=view_fg)
        if s["label"] in ANOMALY_LABELS:
            view_an = anom[y0:y1, x0:x1]
            np.bitwise_or(view_an, local, out=view_an)

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        eroded = cv2.erode(local, k)
        if not eroded.any():
            m = cv2.moments(local)
            if m["m00"] > 0:
                eroded[int(m["m01"] / m["m00"]), int(m["m10"] / m["m00"])] = 1
        view_in = inner[y0:y1, x0:x1]
        np.bitwise_or(view_in, eroded, out=view_in)

    return np.stack([fg, inner, anom]).astype(np.float32)


def worker_init(worker_id):
    info = torch.utils.data.get_worker_info()
    if info is not None:
        info.dataset.rng = np.random.RandomState(info.seed % (2 ** 32))


class PanelDataset(Dataset):

    def __init__(self, root, modality, ids, crop=768, train=True, seed=0,
                 scale_norm=True, heavy_aug=False):
        self.root = root
        self.modality = modality
        self.ids = sorted(ids)
        self.crop = crop
        self.train = train
        self.seed = seed
        self.scale_norm = scale_norm
        self.heavy_aug = heavy_aug
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.ids)

    def _load(self, iid):
        img = cv2.imread(os.path.join(self.root, self.modality, "image", f"{iid}.jpg"),
                         cv2.IMREAD_GRAYSCALE)
        ann = json.load(open(os.path.join(self.root, self.modality, "label", f"{iid}.json")))
        return img, ann["shapes"]

    def _scale_factor(self, shapes):
        sides = [_quad_short_side(s["points"]) for s in shapes if len(s["points"]) >= 3]
        if not sides:
            return 1.0
        med = float(np.median(sides))
        if med <= 0:
            return 1.0
        base = float(np.clip(TARGET_SIDE / med, 1.0, MAX_SCALE))
        if not self.train:
            return base
        return float(np.clip(base * self.rng.uniform(*SCALE_JITTER),
                             MIN_SCALE, MAX_SCALE))

    def __getitem__(self, i):
        iid = self.ids[i]
        img, shapes = self._load(iid)
        f = self._scale_factor(shapes) if self.scale_norm else 1.0

        if self.train:
            img, tgt = self._crop_and_scale(img, shapes, f)
        else:
            if abs(f - 1.0) > 0.02:
                img = cv2.resize(img, None, fx=f, fy=f,
                                 interpolation=cv2.INTER_LINEAR if f > 1 else cv2.INTER_AREA)
                shapes = [{**s, "points": [[x * f, y * f] for x, y in s["points"]]}
                          for s in shapes]
            tgt = build_targets(shapes, *img.shape)

        x = torch.from_numpy(img.astype(np.float32) / 255.0)[None]
        return x, torch.from_numpy(tgt), iid

    def _crop_and_scale(self, img, shapes, f):
        c = self.crop
        win = max(8, int(round(c / f)))
        h, w = img.shape

        centres = [(float(np.mean([p[0] for p in s["points"]])),
                    float(np.mean([p[1] for p in s["points"]]))) for s in shapes]
        if centres and self.rng.rand() < 0.8:
            cx, cy = centres[self.rng.randint(len(centres))]
        else:
            cx, cy = self.rng.uniform(0, w), self.rng.uniform(0, h)
        x0 = int(np.clip(cx - win / 2, 0, max(0, w - win)))
        y0 = int(np.clip(cy - win / 2, 0, max(0, h - win)))

        sub = img[y0:y0 + win, x0:x0 + win]
        local = [{**s, "points": [[(x - x0) * f, (y - y0) * f] for x, y in s["points"]]}
                 for s in shapes]

        if abs(f - 1.0) > 0.02:
            sub = cv2.resize(sub, None, fx=f, fy=f,
                             interpolation=cv2.INTER_LINEAR if f > 1 else cv2.INTER_AREA)
        if sub.shape[0] < c or sub.shape[1] < c:
            sub = np.pad(sub, ((0, max(0, c - sub.shape[0])), (0, max(0, c - sub.shape[1]))))
        sub = sub[:c, :c]

        tgt = build_targets(local, c, c)
        return self._flip_jitter(sub, tgt)

    def _photometric(self, img):
        x = img.astype(np.float32)
        if self.rng.rand() < 0.9:
            x = x * (1.0 + self.rng.uniform(-0.45, 0.45)) + self.rng.uniform(-45, 45)
        if self.rng.rand() < 0.7:
            x = 255.0 * np.power(np.clip(x, 0, 255) / 255.0,
                                 float(np.exp(self.rng.uniform(-0.6, 0.6))))
        if self.rng.rand() < 0.5:
            x = x + self.rng.normal(0, self.rng.uniform(2, 12), x.shape)
        x = np.clip(x, 0, 255).astype(np.uint8)
        if self.rng.rand() < 0.3:
            k = int(self.rng.choice([3, 5]))
            x = cv2.GaussianBlur(x, (k, k), 0)
        elif self.rng.rand() < 0.2:
            x = cv2.addWeighted(x, 1.5, cv2.GaussianBlur(x, (5, 5), 0), -0.5, 0)
        return x

    def _flip_jitter(self, img, tgt):
        if self.rng.rand() < 0.5:
            img, tgt = img[:, ::-1].copy(), tgt[:, :, ::-1].copy()
        if self.rng.rand() < 0.5:
            img, tgt = img[::-1].copy(), tgt[:, ::-1].copy()
        k = self.rng.randint(4)
        if k:
            img = np.rot90(img, k).copy()
            tgt = np.rot90(tgt, k, axes=(1, 2)).copy()
        if self.heavy_aug:
            img = self._photometric(img)
        elif self.rng.rand() < 0.5:
            a = 1.0 + self.rng.uniform(-0.25, 0.25)
            b = self.rng.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        return img, tgt

    def _augment(self, img, tgt):
        h, w = img.shape
        c = self.crop
        if self.rng.rand() < 0.8 and tgt[0].sum() > 0:
            ys, xs = np.nonzero(tgt[0])
            j = self.rng.randint(len(ys))
            cy, cx = ys[j], xs[j]
            y0 = int(np.clip(cy - c // 2, 0, max(0, h - c)))
            x0 = int(np.clip(cx - c // 2, 0, max(0, w - c)))
        else:
            y0 = self.rng.randint(0, max(1, h - c + 1))
            x0 = self.rng.randint(0, max(1, w - c + 1))

        img = img[y0:y0 + c, x0:x0 + c]
        tgt = tgt[:, y0:y0 + c, x0:x0 + c]
        if img.shape[0] < c or img.shape[1] < c:
            ph, pw = c - img.shape[0], c - img.shape[1]
            img = np.pad(img, ((0, ph), (0, pw)))
            tgt = np.pad(tgt, ((0, 0), (0, ph), (0, pw)))

        if self.rng.rand() < 0.5:
            img, tgt = img[:, ::-1].copy(), tgt[:, :, ::-1].copy()
        if self.rng.rand() < 0.5:
            img, tgt = img[::-1].copy(), tgt[:, ::-1].copy()
        k = self.rng.randint(4)
        if k:
            img = np.rot90(img, k).copy()
            tgt = np.rot90(tgt, k, axes=(1, 2)).copy()
        if self.rng.rand() < 0.5:
            a = 1.0 + self.rng.uniform(-0.25, 0.25)
            b = self.rng.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        return img, tgt


def hard_split_ids(root, modality, path="outputs/hard_split.json"):
    d = json.load(open(path))
    ids = {os.path.basename(p)[:-5]
           for p in glob.glob(os.path.join(root, modality, "label", "*.json"))}
    return ([i for i in d["train"] if i in ids], [i for i in d["val"] if i in ids])


def split_ids(root, modality, groups_path, fold, n_folds=5, seed=0,
              folds_path="outputs/folds.json"):
    ids = [os.path.basename(p)[:-5]
           for p in sorted(glob.glob(os.path.join(root, modality, "label", "*.json")))]
    if fold < 0:
        return ids, []
    if not os.path.exists(folds_path):
        raise FileNotFoundError(f"{folds_path} missing -- run `python src/folds.py` first")
    assign = json.load(open(folds_path))
    val = [i for i in ids if assign[i] == fold]
    train = [i for i in ids if assign[i] != fold]
    return train, val
