"""Frame loading and mask-to-quad helpers shared by the YOLO / DETR inference scripts; held-out evaluation of YOLO outlines."""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from kit_tiou import f1, poly


def quad4(c):
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            return a.reshape(4, 2).astype(float).tolist()
        if len(a) < 4:
            break
    return cv2.boxPoints(cv2.minAreaRect(c)).tolist()


def masks_to_quads(res):
    rects, q4, conf = [], [], []
    if res.masks is None:
        return rects, q4, conf
    for m, cf in zip(res.masks.data.cpu().numpy(), res.boxes.conf.cpu().numpy()):
        m = (m > 0.5).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < 20:
            continue
        rects.append(cv2.boxPoints(cv2.minAreaRect(c)).tolist()); q4.append(quad4(c)); conf.append(float(cf))
    return rects, q4, conf


def frame_image(path, mod):
    if mod == "IR":
        return cv2.cvtColor(cv2.imread(path, cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
    return cv2.imread(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="outputs/yolo")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--dump", default=None, help="default outputs/yolo/val_quads_<mod>.json")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    vals, n_gt, n_pred, n_tp, frames, dump = [], 0, 0, 0, [], {}
    for img in sorted(glob.glob(os.path.join(args.data, args.mod, "images", "val", "*.jpg"))):
        iid = os.path.basename(img)[:-4]
        lab = os.path.join("9_16_train_set/train", args.mod, "label", f"{iid}.json")
        gts = [poly(s["points"]) for s in json.load(open(lab, encoding="utf-8"))["shapes"]
               if s["label"] in ("solar_panel", "hotspot", "crack") and len(s["points"]) >= 3]
        res = model.predict(frame_image(img, args.mod), imgsz=args.imgsz, conf=args.conf, retina_masks=True,
                            verbose=False, device=args.device)[0]
        rects, q4, conf = masks_to_quads(res)
        dump[iid] = {"quads": rects, "quads4": q4, "conf": conf}
        qs = [poly(q) for q in rects]
        frames.append((gts, qs))
        n_gt += len(gts); n_pred += len(qs)
        for g in gts:
            best = max((q.intersection(g).area / q.union(g).area for q in qs if q.intersects(g)), default=0.0)
            if best >= 0.5:
                vals.append(best); n_tp += 1
    out = args.dump or os.path.join(args.data, f"val_quads_{args.mod}.json")
    json.dump(dump, open(out, "w"))
    v = np.array(vals)
    k = f1(frames)
    ref = {"EO": 0.9576, "IR": 0.9159}[args.mod]
    print(f"YOLO {args.mod} best: matched mean IoU {v.mean():.4f} (U-Net {ref}), IoU >= 0.9 {np.mean(v >= 0.9):.3f}; "
          f"recall {n_tp / max(n_gt, 1):.3f}, predictions {n_pred} for {n_gt} labelled modules; kit TIoU F1 {k['F1']:.4f} "
          f"(P {k['P']:.4f}, R {k['R']:.4f}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
