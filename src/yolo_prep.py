"""Training labels -> YOLO-seg datasets (validation = held-out scene folds)."""
import argparse, glob, json, os
import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--folds", default="outputs/folds.json")
    ap.add_argument("--out", default="outputs/yolo")
    ap.add_argument("--obb", action="store_true", help="oriented boxes: four corners per module (YOLO-OBB labels)")
    ap.add_argument("--classes2", action="store_true", help="two classes: 0 module, 1 hotspot module (IR only)")
    ap.add_argument("--held-fold", type=int, default=None, help="hold out this fold of --folds for both modalities")
    ap.add_argument("--name", default=None, help="dataset directory name under --out (default: the modality)")
    ap.add_argument("--mods", default="EO,IR")
    ap.add_argument("--full", action="store_true", help="train on every frame (the held-out fold stays as a monitor); "
                                                        "datasets go to <out>/<mod>_full")
    args = ap.parse_args()
    folds = json.load(open(args.folds))
    held = {"EO": 1, "IR": 0}
    if args.held_fold is not None:
        held = {"EO": args.held_fold, "IR": args.held_fold}
    for mod in args.mods.split(","):
        base = os.path.abspath(os.path.join(args.out, args.name or (mod + ("_full" if args.full else ""))))
        n = {"train": 0, "val": 0}
        for split in ("train", "val"):
            os.makedirs(os.path.join(base, "images", split), exist_ok=True)
            os.makedirs(os.path.join(base, "labels", split), exist_ok=True)
        for f in sorted(glob.glob(os.path.join(args.root, mod, "label", "*.json"))):
            iid = os.path.basename(f)[:-5]
            img = os.path.abspath(os.path.join(args.root, mod, "image", f"{iid}.jpg"))
            if not os.path.exists(img):
                continue
            h, w = cv2.imread(img, cv2.IMREAD_GRAYSCALE).shape
            split = "val" if folds.get(iid) == held[mod] else "train"
            splits = ["train", "val"] if (args.full and split == "val") else [split]
            lines = []
            for s in json.load(open(f, encoding="utf-8"))["shapes"]:
                if s["label"] in ("solar_panel", "hotspot", "crack") and len(s["points"]) >= 3:
                    cls = 1 if (args.classes2 and s["label"] == "hotspot") else 0
                    pts = s["points"]
                    if args.obb and len(pts) != 4:
                        pts = cv2.boxPoints(cv2.minAreaRect(np.float32(pts))).tolist()
                    lines.append(f"{cls} " + " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in pts))
            for split in splits:
                link = os.path.join(base, "images", split, f"{iid}.jpg")
                if not os.path.exists(link):
                    os.symlink(img, link)
                open(os.path.join(base, "labels", split, f"{iid}.txt"), "w").write("\n".join(lines))
                n[split] += 1
        open(os.path.join(base, "data.yaml"), "w").write(f"path: {base}\ntrain: images/train\nval: images/val\nnames:\n  0: module\n" + ("  1: hotspot\n" if args.classes2 else ""))
        print(f"{mod}: train {n['train']} frames, val {n['val']} -> {base}/data.yaml", flush=True)


if __name__ == "__main__":
    main()
