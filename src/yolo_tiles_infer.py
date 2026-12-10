"""YOLO-seg on native-resolution EO tiles stitched back into whole frames."""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from kit_tiou import poly
from yolo_eval import masks_to_quads

TILE, XS, Y0, EDGE = 1024, (0, 448, 896), 28, 4


def frame_instances(model, img, device):
    return stitch(img, lambda crop: masks_to_quads(
        model.predict(crop, imgsz=TILE, conf=0.25, retina_masks=True, verbose=False, device=device)[0]))


def stitch(img, predict):
    h, w = img.shape[:2]
    cand = []
    for x0 in XS:
        y0 = min(Y0, max(h - TILE, 0)); x0 = min(x0, max(w - TILE, 0))
        crop = img[y0:y0 + TILE, x0:x0 + TILE]
        rects, q4, conf = predict(crop)
        cw, ch = crop.shape[1], crop.shape[0]
        for r, q, c in zip(rects, q4, conf):
            a = np.float64(r)
            inner = ((x0 > 0 and a[:, 0].min() < EDGE) or (x0 + cw < w and a[:, 0].max() > cw - EDGE) or
                     (y0 > 0 and a[:, 1].min() < EDGE) or (y0 + ch < h and a[:, 1].max() > ch - EDGE))
            if inner:
                continue
            cand.append(((a + [x0, y0]).tolist(), (np.float64(q) + [x0, y0]).tolist(), c))
    cand.sort(key=lambda t: -t[2])
    kept = []
    for r, q, c in cand:
        p = poly(r)
        if all(p.intersection(poly(k[0])).area / max(p.union(poly(k[0])).area, 1e-9) <= 0.5 for k in kept):
            kept.append((r, q, c))
    return {"quads": [k[0] for k in kept], "quads4": [k[1] for k in kept], "conf": [k[2] for k in kept]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--frames", choices=("heldout", "test"), required=True)
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds.json")
    ap.add_argument("--held", type=int, default=1)
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--test-root", default="test_set")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flip", default="", choices=("", "h", "v", "hv"),
                    help="test-time flip: tile the mirrored frame and mirror the outlines back (pixel-index convention of "
                         "src/yolo_test_quads.py --flip)")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    if args.frames == "heldout":
        folds = json.load(open(args.folds))
        items = [(os.path.basename(f)[:-4], f) for f in sorted(glob.glob(os.path.join(args.root, "EO", "image", "*.jpg")))
                 if folds.get(os.path.basename(f)[:-4]) == args.held]
    else:
        items = [(k, os.path.join(args.test_root, k)) for k in sorted(json.load(open(args.cache))) if "/EO/" in k]
    out = {}
    for n, (key, path) in enumerate(items):
        img = cv2.imread(path)
        if args.flip:
            Hh, Ww = img.shape[:2]
            img = np.ascontiguousarray(img[::-1 if "v" in args.flip else 1, ::-1 if "h" in args.flip else 1])
        r = frame_instances(model, img, args.device)
        if args.flip:
            back = lambda q: [[(Ww - 1 - x) if "h" in args.flip else x, (Hh - 1 - y) if "v" in args.flip else y] for x, y in q]
            r = {"quads": [back(q) for q in r["quads"]], "quads4": [back(q) for q in r["quads4"]], "conf": r["conf"]}
        out[key] = r
        if n % 100 == 0:
            print(f"{n}/{len(items)} {key}: {len(out[key]['quads'])} instances", flush=True)
    json.dump(out, open(args.out, "w"))
    print(f"YOLO EO tiles best: {len(items)} frames, {sum(len(v['quads']) for v in out.values())} instances -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
