"""SAM 2.1 prompted redraw of U-Net modules (box, positive and negative points)."""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from kit_tiou import align, f1, poly, scale_quad
from quad_lines import fit_quad_lines

SCALES = (0.97, 0.98, 0.99, 1.0, 1.01, 1.02)


def sam_outlines(model, img, quads, n_neg=4, pad=0.03, device="0"):
    if not quads:
        return [], []
    Q = [np.float32(q) for q in quads]
    C = np.array([q.mean(0) for q in Q])
    boxes, pts, lab = [], [], []
    for i, q in enumerate(Q):
        x0, y0 = q.min(0); x1, y1 = q.max(0); dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
        boxes.append([x0 - dx, y0 - dy, x1 + dx, y1 + dy])
        d = np.linalg.norm(C - C[i], axis=1); d[i] = np.inf
        nb = [j for j in np.argsort(d)[:n_neg] if np.isfinite(d[j])]
        p = [C[i].tolist()] + [C[j].tolist() for j in nb]
        p += [C[i].tolist()] * (1 + n_neg - len(p))
        pts.append(p); lab.append([1] + [0] * len(nb) + [1] * (n_neg - len(nb)))
    res = model(img, bboxes=np.array(boxes), points=np.array(pts), labels=np.array(lab), verbose=False, device=device)[0]
    rects, lines = [], []
    masks = res.masks.data.cpu().numpy() if res.masks is not None else []
    for k, q in enumerate(quads):
        if k >= len(masks):
            rects.append(None); lines.append(None); continue
        m = (masks[k] > 0.5).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            rects.append(None); lines.append(None); continue
        c = max(cnts, key=cv2.contourArea)
        rect = cv2.minAreaRect(c)
        r = cv2.boxPoints(rect).tolist()
        pq, pr = poly(q), poly(r)
        if pq.intersection(pr).area / max(pq.union(pr).area, 1e-9) < 0.7:
            rects.append(None); lines.append(None); continue
        x, y, w, h = cv2.boundingRect(c)
        sub = np.zeros((h, w), np.uint8); cv2.drawContours(sub, [c - [x, y]], -1, 1, -1)
        rl = cv2.minAreaRect(c - [x, y])
        fl = fit_quad_lines(sub, rl)
        rects.append(r); lines.append(r if fl is None else (fl + [x, y]).tolist())
    return rects, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="outputs/yolo/unet_heldout.json")
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--weights", default="sam2.1_l.pt")
    ap.add_argument("--mods", default="IR,EO")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from ultralytics import SAM
    model = SAM(args.weights)
    dump = json.load(open(args.dump))
    summary, saved = {}, {}
    for mod in args.mods.split(","):
        sets = {k: [] for k in ("unet", "lines", "sam", "sam_lines", "avg(sam_lines,lines)", "avg(sam,unet)")}
        n_ok = n_all = 0
        iids = sorted(dump[mod])[:args.frames] if args.frames else sorted(dump[mod])
        for n, iid in enumerate(iids):
            gts = [s["points"] for s in json.load(open(os.path.join(args.root, mod, "label", f"{iid}.json"), encoding="utf-8"))["shapes"]
                   if s["label"] in ("solar_panel", "hotspot", "crack") and len(s["points"]) >= 3]
            img = cv2.imread(os.path.join(args.root, mod, "image", f"{iid}.jpg"))
            if mod == "IR":
                img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            rect, lines = dump[mod][iid]["rect"], dump[mod][iid]["lines"]
            sr, sl = sam_outlines(model, img, rect, device=args.device)
            sam = [b if a is None else a for a, b in zip(sr, rect)]
            saml = [b if a is None else a for a, b in zip(sl, lines)]
            avg = [((np.float64(b) + align(a, b)) / 2).tolist() if c is not None else b for a, b, c in zip(saml, lines, sl)]
            avg_r = [((np.float64(b) + align(a, b)) / 2).tolist() if a is not None else b for a, b in zip(sr, rect)]
            n_ok += sum(a is not None for a in sr); n_all += len(rect)
            saved.setdefault(mod, {})[iid] = {"sam": sr, "sam_lines": sl}
            for k, v in (("unet", rect), ("lines", lines), ("sam", sam), ("sam_lines", saml), ("avg(sam_lines,lines)", avg),
                         ("avg(sam,unet)", avg_r)):
                sets[k].append((gts, v))
            if n % 50 == 0:
                print(f"{mod} {n}/{len(iids)} {iid}: {len(rect)} quads", flush=True)
        res = {}
        for k, fr in sets.items():
            row = {str(s): f1([([poly(g) for g in gts], [poly(scale_quad(q, s)) for q in qs]) for gts, qs in fr]) for s in SCALES}
            best = max(SCALES, key=lambda s: row[str(s)]["F1"])
            res[k] = {"best_scale": best, "F1": row[str(best)]["F1"], "scales": row}
            print(f"{mod} {k:22s}: best x{best} F1 {row[str(best)]['F1']:.4f} (x1.0 {row['1.0']['F1']:.4f})", flush=True)
        summary[mod] = {"frames": len(iids), "sam_used": n_ok, "quads": n_all, "methods": res}
        print(f"SAM refine {mod} best: SAM fitted edges F1 {res['sam_lines']['F1']:.4f}, SAM rectangles {res['sam']['F1']:.4f} "
              f"vs U-Net rectangles {res['unet']['F1']:.4f}, fitted edges {res['lines']['F1']:.4f} ({n_ok} of {n_all} quads "
              f"redrawn; {len(iids)} held-out frames)", flush=True)
    if args.out:
        json.dump(summary, open(args.out, "w"), indent=1)
        json.dump(saved, open(args.out.replace(".json", "_quads.json"), "w"))


if __name__ == "__main__":
    main()
