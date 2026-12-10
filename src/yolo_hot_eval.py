"""Held-out evaluation of two-class YOLO-seg hotspot modules against labelled hotspot modules."""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from kit_tiou import poly
from yolo_eval import frame_image


def instances(res):
    out = []
    if res.masks is None:
        return out
    for m, c, cf in zip(res.masks.data.cpu().numpy(), res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
        cnts, _ = cv2.findContours((m > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c_ = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c_) < 20:
            continue
        out.append((cv2.boxPoints(cv2.minAreaRect(c_)).tolist(), int(c), float(cf)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    scored, n_gt, dump = [], 0, {}
    for img in sorted(glob.glob(os.path.join(args.data, "images", "val", "*.jpg"))):
        iid = os.path.basename(img)[:-4]
        shapes = json.load(open(os.path.join(args.root, "IR", "label", f"{iid}.json"), encoding="utf-8"))["shapes"]
        gts = [poly(s["points"]) for s in shapes if s["label"] == "hotspot" and len(s["points"]) >= 3]
        n_gt += len(gts)
        res = model.predict(frame_image(img, "IR"), imgsz=args.imgsz, conf=0.02, retina_masks=True, verbose=False,
                            device=args.device)[0]
        inst = instances(res)
        dump[iid] = inst
        hot = sorted([(cf, poly(q)) for q, c, cf in inst if c == 1], key=lambda t: -t[0])
        used = set()
        for cf, p in hot:
            best, bj = 0.0, -1
            for j, g in enumerate(gts):
                if j in used or not p.intersects(g):
                    continue
                v = p.intersection(g).area / p.union(g).area
                if v > best:
                    best, bj = v, j
            if best >= 0.5:
                used.add(bj); scored.append((cf, 1))
            else:
                scored.append((cf, 0))
    scored.sort(key=lambda t: -t[0])
    tp = np.cumsum([t for _, t in scored]); k = np.arange(1, len(scored) + 1)
    prec, rec = tp / k, tp / max(n_gt, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    i = int(np.argmax(f1)) if len(f1) else 0
    ap_ = float(np.sum(np.diff(np.r_[0, rec]) * prec)) if len(prec) else 0.0
    at = {t: (float(prec[k_ - 1]), float(rec[k_ - 1])) for t in (0.25, 0.5, 0.7)
          if (k_ := int(sum(cf >= t for cf, _ in scored))) > 0}
    if args.out:
        json.dump({"frames": dump}, open(args.out, "w"))
    if not scored:
        print(f"YOLO hotspot best: no hotspot predictions (one-class model?); instances -> {args.out}", flush=True)
        return
    print(f"YOLO hotspot best: held-out {n_gt} labelled hotspots; best F1 {f1[i]:.3f} at conf >= {scored[i][0]:.3f} "
          f"(P {prec[i]:.3f}, R {rec[i]:.3f}); AP {ap_:.3f}; " +
          ", ".join(f"conf >= {t}: P {p_:.3f} R {r_:.3f}" for t, (p_, r_) in at.items()), flush=True)


if __name__ == "__main__":
    main()
