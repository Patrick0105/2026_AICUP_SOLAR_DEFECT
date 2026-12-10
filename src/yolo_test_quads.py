"""YOLO outlines (masks or boxes) for every cached test quad."""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kit_tiou import match_outlines
from yolo_eval import frame_image, masks_to_quads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--test-root", default="test_set")
    ap.add_argument("--eo-weights", required=True)
    ap.add_argument("--ir-weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out-dir", default="outputs/ir")
    ap.add_argument("--mods", default="EO,IR", help="only these modalities' frames (e.g. IR for an IR-only model)")
    ap.add_argument("--flip", default="", choices=("", "h", "v", "hv"),
                    help="test-time flip: predict on the mirrored frame and mirror the outlines back (pixel-index "
                         "contours: x -> W - 1 - x)")
    ap.add_argument("--raw-name", default="yolo_quads_test_raw.json", help="file name of the raw instances")
    ap.add_argument("--raw-only", action="store_true", help="write the raw instances only (e.g. a scale TTA pass)")
    ap.add_argument("--boxes", action="store_true",
                    help="outlines from the detection boxes instead of the masks (11/25: the 1920 px YOLO11l's masks come out "
                         "eroded, 23 x 47 px inside its 36 x 61 px boxes, on every input path; the new site's modules are "
                         "axis-parallel, so the box is the outline); flips map back as continuous coordinates, x -> W - x")
    args = ap.parse_args()
    from ultralytics import YOLO
    mods = args.mods.split(",")
    cache = {k: v for k, v in json.load(open(args.cache)).items() if ("EO" if "/EO/" in k else "IR") in mods}
    models = {m: YOLO(w) for m, w in (("EO", args.eo_weights), ("IR", args.ir_weights)) if m in mods}
    raw, outs = {}, {v: {} for v in ("swap", "avg", "swap4", "avg4")}
    n_q = 0
    n_m = {v: 0 for v in outs}
    for n, k in enumerate(sorted(cache)):
        mod = "EO" if "/EO/" in k else "IR"
        quads = cache[k]["quads"]
        img = frame_image(os.path.join(args.test_root, k), mod)
        Hh, Ww = img.shape[:2]
        if args.flip:
            img = np.ascontiguousarray(img[::-1 if "v" in args.flip else 1, ::-1 if "h" in args.flip else 1])
        res = models[mod].predict(img, imgsz=args.imgsz, conf=args.conf,
                                  retina_masks=True, verbose=False, device=args.device)[0]
        if args.boxes:
            bx = res.boxes.xyxy.cpu().numpy().tolist(); conf = res.boxes.conf.cpu().numpy().tolist()
            rects = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]] for x1, y1, x2, y2 in bx]; q4 = [list(q) for q in rects]
        else:
            rects, q4, conf = masks_to_quads(res)
        if args.flip:
            e = 0 if args.boxes else 1
            back = lambda q: [[(Ww - e - x) if "h" in args.flip else x, (Hh - e - y) if "v" in args.flip else y] for x, y in q]
            rects, q4 = [back(q) for q in rects], [back(q) for q in q4]
        raw[k] = {"quads": [[[round(x, 2), round(y, 2)] for x, y in q] for q in rects],
                  "quads4": [[[round(x, 2), round(y, 2)] for x, y in q] for q in q4], "conf": [round(c, 4) for c in conf]}
        for v in outs:
            alt = match_outlines(quads, q4 if v.endswith("4") else rects, 0.7, v.rstrip("4"))
            outs[v][k] = [None if a is None else [[round(x, 2), round(y, 2)] for x, y in a] for a in alt]
            n_m[v] += sum(a is not None for a in alt)
        n_q += len(quads)
        if n % 100 == 0:
            print(f"{n}/{len(cache)} {k}: {len(quads)} cached quads, {len(rects)} YOLO instances", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(raw, open(os.path.join(args.out_dir, args.raw_name), "w"))
    if args.flip or args.raw_only:
        print(f"flip {args.flip or 'none'}, imgsz {args.imgsz}: raw instances only -> {args.out_dir}/{args.raw_name}", flush=True)
        return
    for v, o in outs.items():
        json.dump(o, open(os.path.join(args.out_dir, f"yolo_quads_test_{v}.json"), "w"))
    print(f"YOLO test quads best: of {n_q} cached test quads " +
          ", ".join(f"{v} {n_m[v]}" for v in outs) + f" have a YOLO outline -> {args.out_dir}/yolo_quads_test_*.json",
          flush=True)


if __name__ == "__main__":
    main()
