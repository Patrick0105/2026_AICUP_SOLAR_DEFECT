"""YOLO-OBB inference on IR frames or native-resolution EO tiles."""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from kit_tiou import poly
from yolo_eval import frame_image

TILE, XS, Y0, EDGE = 1024, (0, 448, 896), 28, 4


def obb_quads(res):
    if res.obb is None or len(res.obb) == 0:
        return [], []
    return res.obb.xyxyxyxy.cpu().numpy().tolist(), res.obb.conf.cpu().numpy().tolist()


def nms(cands, thr=0.5):
    cands.sort(key=lambda t: -t[1])
    kept = []
    for q, c in cands:
        p = poly(q)
        if all(p.intersection(poly(k[0])).area / max(p.union(poly(k[0])).area, 1e-9) <= thr for k in kept):
            kept.append((q, c))
    return kept


def frame_obb(model, img, mod, device, imgsz, tile_imgsz=TILE):
    if mod == "IR":
        q, c = obb_quads(model.predict(img, imgsz=imgsz, conf=0.25, verbose=False, device=device)[0])
        return {"quads": q, "conf": c}
    h, w = img.shape[:2]
    cands = []
    for x0 in XS:
        y0 = min(Y0, max(h - TILE, 0)); x0 = min(x0, max(w - TILE, 0))
        crop = img[y0:y0 + TILE, x0:x0 + TILE]
        cw, ch = crop.shape[1], crop.shape[0]
        qs, cs = obb_quads(model.predict(crop, imgsz=tile_imgsz, conf=0.25, verbose=False, device=device)[0])
        for q, c in zip(qs, cs):
            a = np.float64(q)
            inner = ((x0 > 0 and a[:, 0].min() < EDGE) or (x0 + cw < w and a[:, 0].max() > cw - EDGE) or
                     (y0 > 0 and a[:, 1].min() < EDGE) or (y0 + ch < h and a[:, 1].max() > ch - EDGE))
            if not inner:
                cands.append(((a + [x0, y0]).tolist(), c))
    kept = nms(cands)
    return {"quads": [k[0] for k in kept], "conf": [k[1] for k in kept]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--frames", choices=("heldout", "test"), required=True)
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds.json")
    ap.add_argument("--held", type=int, default=1)
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--test-root", default="test_set")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--eo-imgsz", type=int, default=TILE, help="EO tiles go in at this size (a scale pass: 896, 1152)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flip", default="", choices=("", "h", "v", "hv"),
                    help="predict on the mirrored frame and mirror the boxes back (x -> W - x); src/align_flips.py "
                         "then removes any constant offset")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    if args.frames == "heldout":
        folds = json.load(open(args.folds))
        items = [(os.path.basename(f)[:-4], f) for f in sorted(glob.glob(os.path.join(args.root, args.mod, "image", "*.jpg")))
                 if folds.get(os.path.basename(f)[:-4]) == args.held]
    else:
        items = [(k, os.path.join(args.test_root, k)) for k in sorted(json.load(open(args.cache))) if f"/{args.mod}/" in k]
    out = {}
    for n, (key, path) in enumerate(items):
        img = frame_image(path, args.mod)
        if args.flip:
            H, W = img.shape[:2]
            img = np.ascontiguousarray(img[::-1 if "v" in args.flip else 1, ::-1 if "h" in args.flip else 1])
        out[key] = frame_obb(model, img, args.mod, args.device, args.imgsz, args.eo_imgsz)
        if args.flip:
            out[key]["quads"] = [[[(W - x) if "h" in args.flip else x, (H - y) if "v" in args.flip else y] for x, y in q]
                                 for q in out[key]["quads"]]
        if n % 100 == 0:
            print(f"{n}/{len(items)} {key}: {len(out[key]['quads'])} boxes", flush=True)
    json.dump(out, open(args.out, "w"))
    print(f"YOLO OBB {args.mod} best: {len(items)} frames, {sum(len(v['quads']) for v in out.values())} boxes -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
