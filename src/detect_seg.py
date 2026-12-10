"""Turn the U-Net foreground / interior / anomaly maps into quadrilaterals per module."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from scipy import ndimage

ANOMALY_CLASS = {"EO": "crack", "IR": "hotspot"}
from quad_lines import fit_quad_lines

DEFAULTS = {"t_fg": 0.5, "t_inner": 0.5, "t_anom": 0.5, "min_area": 40, "min_side": 4,
            "max_aspect": 6.0, "max_objects": 500, "seed_min_frac": 0.05,
            "anom_stat": "mean"}


def pad_to(x, mult=32):
    h, w = x.shape[-2:]
    ph, pw = (-h) % mult, (-w) % mult
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph))
    return x, h, w


@torch.no_grad()
def predict_maps(model, gray, device, amp_dtype=torch.bfloat16, infer_scale=1.0):
    x = torch.from_numpy(gray.astype(np.float32) / 255.0)[None, None].to(device)
    if infer_scale != 1.0:
        x = torch.nn.functional.interpolate(x, scale_factor=infer_scale,
                                            mode="bilinear", align_corners=False)
    x, h, w = pad_to(x)
    with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype,
                        enabled=device.startswith("cuda")):
        logits = model(x)
    return torch.sigmoid(logits.float())[0, :, :h, :w].cpu().numpy()


def instances(maps, modality, t_fg=0.5, t_inner=0.5, t_anom=0.5,
              min_area=40, min_side=4, max_aspect=6.0, max_objects=500,
              seed_min_frac=0.05, anom_stat="mean", return_score=False, quad_lines=False):
    fg_p, in_p, an_p = maps
    fg = (fg_p > t_fg)
    seeds = ((in_p > t_inner) & fg).astype(np.uint8)
    if seeds.sum() == 0:
        return []

    n, lab = cv2.connectedComponents(seeds)
    if n <= 1:
        return []

    if seed_min_frac > 0 and n > 2:
        areas = np.bincount(lab.ravel(), minlength=n)[1:]
        keep = areas >= seed_min_frac * float(areas.max())
        if not keep.all():
            remap = np.zeros(n, np.int32)
            remap[1:][keep] = np.arange(1, int(keep.sum()) + 1)
            lab = remap[lab]
            seeds = (lab > 0).astype(np.uint8)
            n = int(keep.sum()) + 1
            if n <= 1:
                return []

    inv = (seeds == 0).astype(np.uint8)
    _, dt_lab = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 3,
                                                labelType=cv2.DIST_LABEL_CCOMP)
    mapping = np.zeros(int(dt_lab.max()) + 1, np.int32)
    ys, xs = np.nonzero(seeds)
    mapping[dt_lab[ys, xs]] = lab[ys, xs]
    inst = np.where(fg, mapping[dt_lab], 0)

    out = []
    for i, sl in enumerate(ndimage.find_objects(inst), start=1):
        if sl is None:
            continue
        sub = (inst[sl] == i).astype(np.uint8)
        if int(sub.sum()) < min_area:
            continue
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        rect = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
        w, h = rect[1]
        if min(w, h) < min_side:
            continue
        if min(w, h) > 0 and max(w, h) / min(w, h) > max_aspect:
            continue
        y0, x0 = sl[0].start, sl[1].start
        av = an_p[sl][sub > 0]
        if anom_stat == "max":
            score = float(av.max())
        elif anom_stat == "p90":
            score = float(np.percentile(av, 90))
        else:
            score = float(av.mean())
        is_anom = score > t_anom
        o = {
            "label": ANOMALY_CLASS[modality] if is_anom else "solar_panel",
            "points": [[round(float(x) + x0, 2), round(float(y) + y0, 2)]
                       for x, y in cv2.boxPoints(rect)],
            "_area": float(w * h),
        }
        if return_score:
            o["anom_score"] = score
        if quad_lines:
            q = fit_quad_lines(sub, rect)
            o["points_lines"] = o["points"] if q is None else \
                [[round(float(x) + x0, 2), round(float(y) + y0, 2)] for x, y in q]
        out.append(o)

    if len(out) > max_objects:
        out.sort(key=lambda o: -o["_area"])
        out = out[:max_objects]
    for o in out:
        o.pop("_area", None)
    return out


TARGET_SIDE = 60.0
MAX_SCALE = 3.0
PANEL_ASPECT = 1.65


def _median_side(objs):
    if not objs:
        return None
    sides = []
    for o in objs:
        (w, h) = cv2.minAreaRect(np.asarray(o["points"], np.float32))[1]
        if w > 0 and h > 0:
            sides.append(np.sqrt(w * h / PANEL_ASPECT))
    return float(np.median(sides)) if sides else None


def adaptive_scale(maps_fn, modality, t_fg, t_inner, t_anom,
                   target=TARGET_SIDE, max_scale=MAX_SCALE):
    first = instances(maps_fn(1.0), modality, t_fg=t_fg, t_inner=t_inner, t_anom=t_anom)
    side = _median_side(first)
    if not side:
        return 1.0, first
    return float(np.clip(target / side, 1.0, max_scale)), first


def detect(model, gray, modality, device, adaptive=True, target=TARGET_SIDE,
           max_scale=MAX_SCALE, **kw):
    p = dict(DEFAULTS)
    p.update(kw)

    def maps_fn(sc):
        return predict_maps(model, gray, device, infer_scale=sc)

    if not adaptive:
        return instances(maps_fn(1.0), modality, **p)

    sc, first = adaptive_scale(maps_fn, modality, p["t_fg"], p["t_inner"], p["t_anom"],
                               target, max_scale)
    if sc <= 1.0:
        return first
    objs = instances(maps_fn(sc), modality, t_fg=p["t_fg"], t_inner=p["t_inner"],
                     t_anom=p["t_anom"], min_area=int(p["min_area"] * sc * sc),
                     min_side=max(2, int(p["min_side"] * sc)))
    for o in objs:
        o["points"] = [[round(x / sc, 2), round(y / sc, 2)] for x, y in o["points"]]
    return objs
