"""RT-DETR inference on IR frames or native-resolution EO tiles."""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from yolo_eval import frame_image
from yolo_obb_infer import EDGE, TILE, XS, Y0, nms


def boxes(model, img, imgsz, conf, device):
    res = model.predict(img, imgsz=imgsz, conf=conf, verbose=False, device=device)[0]
    return res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.conf.cpu().numpy().tolist()


def frame_boxes(model, img, mod, imgsz, conf, device):
    if mod == "IR":
        return boxes(model, img, imgsz, conf, device)
    h, w = img.shape[:2]
    cands = []
    for x0 in XS:
        y0 = min(Y0, max(h - TILE, 0)); x0 = min(x0, max(w - TILE, 0))
        crop = img[y0:y0 + TILE, x0:x0 + TILE]
        cw, ch = crop.shape[1], crop.shape[0]
        for (x1, y1, x2, y2), c in zip(*boxes(model, crop, imgsz, conf, device)):
            inner = ((x0 > 0 and x1 < EDGE) or (x0 + cw < w and x2 > cw - EDGE) or
                     (y0 > 0 and y1 < EDGE) or (y0 + ch < h and y2 > ch - EDGE))
            if not inner:
                X1, Y1, X2, Y2 = x1 + x0, y1 + y0, x2 + x0, y2 + y0
                cands.append(([[X2, Y2], [X1, Y2], [X1, Y1], [X2, Y1]], c))
    kept = nms(cands)
    return [[q[2][0], q[2][1], q[0][0], q[0][1]] for q, c in kept], [c for q, c in kept]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mod", default="IR")
    ap.add_argument("--frames", choices=("heldout", "test"), required=True)
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds_groups.json")
    ap.add_argument("--held", type=int, default=1)
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--test-root", default="test_set")
    ap.add_argument("--imgsz", type=int, default=1280, help="IR frames (EO tiles: 1024)")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--device", default="0")
    ap.add_argument("--flip", default="", choices=("", "h", "v", "hv"),
                    help="predict on the mirrored frame and mirror the boxes back (x -> W - x)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from ultralytics import RTDETR
    model = RTDETR(args.weights)
    if args.frames == "heldout":
        folds = json.load(open(args.folds))
        items = [(os.path.basename(f)[:-4], f) for f in sorted(glob.glob(os.path.join(args.root, args.mod, "image", "*.jpg")))
                 if folds.get(os.path.basename(f)[:-4]) == args.held]
    else:
        items = [(k, os.path.join(args.test_root, k)) for k in sorted(json.load(open(args.cache))) if f"/{args.mod}/" in k]
    out = {}
    for n, (key, path) in enumerate(items):
        img = frame_image(path, args.mod)
        H, W = img.shape[:2]
        if args.flip:
            img = np.ascontiguousarray(img[::-1 if "v" in args.flip else 1, ::-1 if "h" in args.flip else 1])
        quads, conf = [], []
        for (x1, y1, x2, y2), c in zip(*frame_boxes(model, img, args.mod, args.imgsz, args.conf, args.device)):
            if "h" in args.flip:
                x1, x2 = W - x2, W - x1
            if "v" in args.flip:
                y1, y2 = H - y2, H - y1
            quads.append([[round(x2, 2), round(y2, 2)], [round(x1, 2), round(y2, 2)], [round(x1, 2), round(y1, 2)],
                          [round(x2, 2), round(y1, 2)]])
            conf.append(round(c, 4))
        out[key] = {"quads": quads, "conf": conf}
        if n % 100 == 0:
            print(f"{n}/{len(items)} {key}: {len(quads)} boxes", flush=True)
    json.dump(out, open(args.out, "w"))
    print(f"RT-DETR {args.mod} {args.frames}: {len(out)} frames, {sum(len(v['quads']) for v in out.values())} boxes -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
