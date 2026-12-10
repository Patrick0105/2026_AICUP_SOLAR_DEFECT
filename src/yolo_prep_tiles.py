"""EO training frames as native-resolution tiles for YOLO."""
from __future__ import annotations

import argparse, glob, json, os

import cv2
from shapely.geometry import Polygon, box

TILE, XS, Y0 = 1024, (0, 448, 896), 28


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds.json")
    ap.add_argument("--held", type=int, default=1)
    ap.add_argument("--full", action="store_true", help="the held-out fold also goes into training (monitor only)")
    ap.add_argument("--out", default="outputs/yolo")
    ap.add_argument("--name", required=True)
    ap.add_argument("--obb", action="store_true", help="oriented boxes: the clipped module's min-area rectangle (YOLO-OBB)")
    args = ap.parse_args()
    folds = json.load(open(args.folds))
    base = os.path.abspath(os.path.join(args.out, args.name))
    n = {"train": 0, "val": 0}
    for split in ("train", "val"):
        os.makedirs(os.path.join(base, "images", split), exist_ok=True)
        os.makedirs(os.path.join(base, "labels", split), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(args.root, "EO", "label", "*.json"))):
        iid = os.path.basename(f)[:-5]
        img = cv2.imread(os.path.join(args.root, "EO", "image", f"{iid}.jpg"))
        if img is None:
            continue
        h, w = img.shape[:2]
        split = "val" if folds.get(iid) == args.held else "train"
        splits = ["train", "val"] if (args.full and split == "val") else [split]
        polys = []
        for s in json.load(open(f, encoding="utf-8"))["shapes"]:
            if s["label"] in ("solar_panel", "hotspot", "crack") and len(s["points"]) >= 3:
                p = Polygon(s["points"])
                polys.append(p if p.is_valid else p.buffer(0))
        for x0 in XS:
            y0 = min(Y0, max(h - TILE, 0)); x0 = min(x0, max(w - TILE, 0))
            crop = img[y0:y0 + TILE, x0:x0 + TILE]
            cw, ch = crop.shape[1], crop.shape[0]
            win = box(x0, y0, x0 + cw, y0 + ch)
            lines = []
            for p in polys:
                if p.area <= 0 or not p.intersects(win):
                    continue
                c = p.intersection(win)
                if c.area < 0.3 * p.area:
                    continue
                if c.geom_type != "Polygon":
                    c = max(getattr(c, "geoms", [c]), key=lambda g: g.area)
                    if c.geom_type != "Polygon":
                        continue
                xy = list(c.exterior.coords)[:-1]
                if args.obb:
                    import numpy as np
                    xy = cv2.boxPoints(cv2.minAreaRect(np.float32(xy))).tolist()
                lines.append("0 " + " ".join(f"{min(max((x - x0) / cw, 0), 1):.6f} {min(max((y - y0) / ch, 0), 1):.6f}" for x, y in xy))
            for sp in splits:
                name = f"{iid}_x{x0}"
                cv2.imwrite(os.path.join(base, "images", sp, f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                open(os.path.join(base, "labels", sp, f"{name}.txt"), "w").write("\n".join(lines))
                n[sp] += 1
    open(os.path.join(base, "data.yaml"), "w").write(f"path: {base}\ntrain: images/train\nval: images/val\nnames:\n  0: module\n")
    print(f"EO tiles: train {n['train']}, val {n['val']} -> {base}/data.yaml", flush=True)


if __name__ == "__main__":
    main()
