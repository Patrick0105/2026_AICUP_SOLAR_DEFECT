"""YOLO / RT-DETR training on IR with the new site's look (brightness styling)."""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

TW, TH = 8, 16
SRC = np.float32([[0, 0], [TW - 1, 0], [TW - 1, TH - 1], [0, TH - 1]])
V = np.abs(np.linspace(-1, 1, TH))


def texture(gain, end=(0.1, 0.5), power=8.0, streak=0.1, noise=0.03):
    prof = 1 - np.random.uniform(*end) * V ** power
    u = cv2.resize(np.random.normal(0, streak, (1, 3)).astype(np.float32), (TW, 1), interpolation=cv2.INTER_LINEAR)
    n = cv2.resize(np.random.normal(0, noise, (5, 3)).astype(np.float32), (TW, TH), interpolation=cv2.INTER_CUBIC)
    return (gain * prof[:, None] * (1 + u + n)).astype(np.float32)


def style(img, segs, column=0.18, single=0.08):
    H, W = img.shape[:2]
    quads, short = [], []
    for s in segs:
        q = cv2.boxPoints(cv2.minAreaRect(np.float32(s)))
        a, b = np.hypot(*(q[1] - q[0])), np.hypot(*(q[2] - q[1]))
        if a > b:
            q = np.roll(q, -1, axis=0); a, b = b, a
        if a >= 4:
            quads.append(q); short.append((q[1] - q[0]) / a)
    gain = np.ones((H, W), np.float32)
    if not quads:
        return img
    short = np.array(short)
    th = np.arctan2(short[:, 1], short[:, 0])
    th = 0.5 * np.arctan2(np.sin(2 * th).mean(), np.cos(2 * th).mean())
    side = np.median([np.hypot(*(q[1] - q[0])) for q in quads])
    col = np.array([q.mean(0) @ [np.cos(th), np.sin(th)] for q in quads]) / side
    c0 = col.min()
    nodes = np.random.normal(0, column, int(col.max() - c0) + 2)
    for q, c in zip(quads, col):
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 1, [W, H])
        if x1 <= x0 or y1 <= y0:
            continue
        M = cv2.getPerspectiveTransform(SRC, np.float32(q - [x0, y0]))
        g = np.exp(np.interp(c - c0, np.arange(len(nodes)), nodes) + np.random.normal(0, single))
        w = cv2.warpPerspective(texture(g), M, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR)
        roi = gain[y0:y1, x0:x1]
        m = w > 0
        roi[m] = w[m]
    gain = cv2.GaussianBlur(gain, (0, 0), 1.5)
    return np.clip(img.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


def last_weights(args, task):
    p = f"runs/{task}/outputs/yolo/runs/{args.name}/weights/last.pt"
    return p if args.resume and os.path.exists(p) else None


def finished(args, task, epochs):
    p = f"runs/{task}/outputs/yolo/runs/{args.name}/results.csv"
    return args.resume and os.path.exists(p) and sum(1 for _ in open(p)) > epochs


def run(model, **kw):
    model.train(**kw)
    sys.stdout.flush()
    os._exit(0)


def train_rtdetr(args):
    from ultralytics import RTDETR
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from ultralytics.models.rtdetr.val import RTDETRDataset

    class StyledDataset(RTDETRDataset):
        def get_image_and_label(self, index):
            label = super().get_image_and_label(index)
            if np.random.random() < args.p and not (args.no_style_pseudo and os.path.basename(label["im_file"]).startswith("pseudo_")):
                h, w = label["img"].shape[:2]
                b = label["instances"].bboxes * [w, h, w, h]
                x0, y0 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2
                x1, y1 = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
                label["img"] = style(label["img"], np.stack([x0, y0, x1, y0, x1, y1, x0, y1], 1).reshape(-1, 4, 2))
            return label

    class StyledTrainer(RTDETRTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                ds.__class__ = StyledDataset
            return ds

    opt = dict(optimizer="AdamW", lr0=1e-4, weight_decay=1e-4, cos_lr=True) if args.adamw else {}
    if finished(args, "detect", 80):
        return
    last = last_weights(args, "detect")
    run(RTDETR(last or args.weights or "rtdetr-l.pt"), trainer=StyledTrainer, data=args.data, imgsz=args.imgsz, epochs=80,
        batch=args.batch or 2, device=args.device, workers=args.workers or 4, seed=args.seed, project="outputs/yolo/runs",
        name=args.name, exist_ok=True, plots=False, verbose=False, resume=bool(last), **opt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="outputs/yolo/IR_full/data.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--p", type=float, default=0.8, help="share of frames styled")
    ap.add_argument("--no-style-pseudo", action="store_true",
                    help="leave the pseudo-labelled new-site test frames (pseudo_*, scripts/pseudo_ir.sh) unstyled: they already look so")
    ap.add_argument("--rtdetr", action="store_true", help="RT-DETR-L on the module boxes instead of YOLO11l-seg")
    ap.add_argument("--obb", action="store_true", help="YOLO11l-OBB instead of YOLO11l-seg")
    ap.add_argument("--detect", action="store_true",
                    help="YOLO11l (boxes only) instead of YOLO11l-seg (11/25: the new site's modules are axis-parallel and the "
                         "1920 px seg model's boxes beat its masks; without the 1/4-resolution mask prototypes a higher input fits)")
    ap.add_argument("--weights", default="", help="starting weights instead of the family's default")
    ap.add_argument("--batch", type=int, default=0, help="0: the family's default, set for 16 GB")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=0, help="0: the family's default")
    ap.add_argument("--adamw", action="store_true", help="RT-DETR: AdamW at 1e-4 instead of the automatic choice")
    ap.add_argument("--resume", action="store_true", help="continue from the run's last checkpoint when there is one")
    args = ap.parse_args()
    if args.rtdetr:
        return train_rtdetr(args)
    from ultralytics import YOLO
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.models.yolo.segment import SegmentationTrainer

    class StyledDataset(YOLODataset):
        def get_image_and_label(self, index):
            label = super().get_image_and_label(index)
            if np.random.random() < args.p and not (args.no_style_pseudo and os.path.basename(label["im_file"]).startswith("pseudo_")):
                h, w = label["img"].shape[:2]
                label["img"] = style(label["img"], label["instances"].segments * [w, h])
            return label

    if args.obb:
        from ultralytics.models.yolo.obb import OBBTrainer

        class StyledOBB(OBBTrainer):
            def build_dataset(self, img_path, mode="train", batch=None):
                ds = super().build_dataset(img_path, mode, batch)
                if mode == "train":
                    ds.__class__ = StyledDataset
                return ds

        if finished(args, "obb", args.epochs):
            return
        last = last_weights(args, "obb")
        run(YOLO(last or args.weights or "yolo11l-obb.pt"),
            trainer=StyledOBB, data=args.data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch or 4, device=args.device,
            workers=args.workers or 8, seed=args.seed, resume=bool(last),
            project="outputs/yolo/runs", name=args.name, exist_ok=True, patience=25, plots=False, degrees=10, fliplr=0.5, flipud=0.5,
            mosaic=1.0, close_mosaic=10)
        return

    if args.detect:
        from ultralytics.models.yolo.detect import DetectionTrainer

        class StyledDet(DetectionTrainer):
            def build_dataset(self, img_path, mode="train", batch=None):
                ds = super().build_dataset(img_path, mode, batch)
                if mode == "train":
                    ds.__class__ = StyledDataset
                return ds

        if finished(args, "detect", args.epochs):
            return
        last = last_weights(args, "detect")
        run(YOLO(last or args.weights or "yolo11l.pt"),
            trainer=StyledDet, data=args.data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch or 2, device=args.device,
            workers=args.workers or 8, seed=args.seed, resume=bool(last),
            project="outputs/yolo/runs", name=args.name, exist_ok=True, patience=25, plots=False, degrees=10, fliplr=0.5, flipud=0.5,
            mosaic=1.0, close_mosaic=10)
        return

    class StyledTrainer(SegmentationTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                ds.__class__ = StyledDataset
            return ds

    if finished(args, "segment", args.epochs):
        return
    last = last_weights(args, "segment")
    run(YOLO(last or args.weights or "yolo11l-seg.pt"),
        trainer=StyledTrainer, data=args.data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch or 2, device=args.device,
        workers=args.workers or 8, seed=args.seed, project="outputs/yolo/runs", name=args.name, exist_ok=True, patience=25,
        retina_masks=True, resume=bool(last),
        plots=False, degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, overlap_mask=True, mask_ratio=4)


if __name__ == "__main__":
    main()
