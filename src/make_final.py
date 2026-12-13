"""Test images + U-Net checkpoints + outline recipes + selection lists -> submission JSON (the single assembly entry point)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections.abc import Mapping

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from hot_blob import blob_contrast, hot_blob, sat_dot_contrast
from test_domain import channel_spread


def stem(key):
    return os.path.splitext(os.path.basename(key))[0]


def unet_pass(models, gray, mod, cfg, device):
    from detect_seg import DEFAULTS
    from predict_seg import detect_adaptive
    u = cfg["unet"]
    th = dict(DEFAULTS)
    th.update({"t_fg": u["t_fg"], "t_inner": u["t_inner"][mod], "t_anom": 1.0,
               "anom_stat": u["anom_stat"], "return_score": True})
    if u.get("quad_lines"):
        th["quad_lines"] = True
    return detect_adaptive(models, gray, mod, device, th, target=u["target_side"],
                           max_scale=u["max_scale"])


def crack_scale_p90(model, gray, quads, cfg, device):
    from crack_rescore import anomaly_map, quad_side, quad_stats
    c = cfg["crack"]["scale_rescore"]
    side = float(np.median([quad_side(q) for q in quads]))
    if side >= c["trigger_below_side"]:
        return None
    scale = float(np.clip(c["crack_side"] / side, 1.0, c["max_scale"]))
    an = anomaly_map(model, gray, scale, device)
    out = []
    for q in quads:
        s = quad_stats(an, np.asarray(q, np.float32) * scale)
        out.append(s[c["stat"]] if s else 0.0)
    return out


def align_to_index(ref_quads, quads, score, stats, min_iou=0.5, min_cover=0.5):
    """Express one image of a U-Net rerun in the module index of the reference cache.

    The intermediate files in outputs/ir refer to modules by their position and corner
    coordinates in the reference cache, and a rerun on other hardware can move a corner by a
    pixel. Every reference module therefore takes the anomaly score of the rerun quad matched
    to it one-to-one by IoU (>= min_iou), else of the rerun quad covering most of it
    (>= min_cover of its area), else 0; rerun quads outside the index are not used.
    """
    from scipy.optimize import linear_sum_assignment
    from shapely.geometry import Polygon

    def poly(q):
        p = Polygon(q)
        return p if p.is_valid else p.buffer(0)

    stats["index"] += len(ref_quads)
    stats["rerun"] += len(quads)
    out = [0.0] * len(ref_quads)
    if not ref_quads or not quads:
        stats["absent"] += len(ref_quads)
        stats["outside"] += len(quads)
        return ref_quads, out
    pr, pn = [poly(q) for q in ref_quads], [poly(q) for q in quads]
    inter = np.zeros((len(pr), len(pn)))
    iou = np.zeros_like(inter)
    for j, a in enumerate(pr):
        for i, b in enumerate(pn):
            if a.intersects(b):
                inter[j, i] = a.intersection(b).area
                iou[j, i] = inter[j, i] / max(a.area + b.area - inter[j, i], 1e-9)
    matched = {j: i for j, i in zip(*linear_sum_assignment(-iou)) if iou[j, i] >= min_iou}
    for j in range(len(pr)):
        if j in matched:
            i = matched[j]
            out[j] = score[i]
            dev = float(np.abs(np.asarray(ref_quads[j], float) - np.asarray(quads[i], float)).max())
            stats["matched"] += 1
            stats["identical"] += dev == 0
            stats["within_1px"] += dev <= 1
            continue
        cover = inter[j] / max(pr[j].area, 1e-9)
        if cover.max() >= min_cover:
            out[j] = score[int(cover.argmax())]
            stats["covered"] += 1
        else:
            stats["absent"] += 1
    stats["outside"] += len(quads) - len(matched)
    return ref_quads, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.json")
    ap.add_argument("--test-root", required=True)
    ap.add_argument("--test-images", required=True)
    ap.add_argument("--dump-flags", default=None, help="analysis only: write every flagged hotspot panel with its tier")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache", default=None,
                    help="JSON of per-image U-Net quads/scores and crack-scale p90; written on the "
                         "first run, read afterwards so rule changes need no GPU")
    ap.add_argument("--ref-cache", default=None,
                    help="with a U-Net rerun (no existing --cache file): express the rerun in the module "
                         "index of this cache, which the intermediate files in outputs/ir are keyed by")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    cache = json.load(open(args.cache)) if args.cache and os.path.exists(args.cache) else None
    new_cache = {}
    ref = json.load(open(args.ref_cache)) if args.ref_cache and not cache else None
    align_stats = dict.fromkeys(("index", "rerun", "matched", "identical", "within_1px", "covered", "absent",
                                 "outside"), 0)

    keys = [r["filename"] for r in csv.DictReader(open(args.test_images, encoding="utf-8"))]
    path = lambda k: os.path.join(args.test_root, k.split("/", 1)[1] if k.startswith("test/") else k)

    site = {}
    for k in keys:
        if "/IR/" in k:
            site[stem(k)] = "new" if channel_spread(path(k)) > cfg["site"]["colour_threshold"] else "old"
    print(f"sites: {sum(v == 'new' for v in site.values())} new / {sum(v == 'old' for v in site.values())} training-like")

    if not cache:
        from ensemble import load_models
    models = None if cache else {"EO": load_models([cfg["models"]["eo"]], args.device),
                                 "IR": load_models([cfg["models"]["ir"]], args.device)}
    hb = cfg["hotspot"]["hot_blob"]
    txt = cfg["text"]
    crack_by_frame = ({k: v["reason"] for k, v in json.load(open(txt["crack_by_frame"]))["frames"].items()}
                      if txt.get("crack_by_frame") else {})
    ism = {site_cfg[rule]["probs"]: None for site_cfg in (cfg["hotspot"]["new_site"], cfg["hotspot"]["old_site"])
           for rule in ("ism_topk", "ism_min") if site_cfg.get(rule)}
    for p in ism:
        ism[p] = json.load(open(p))["frames"]
    sub = {}
    flags_dump = []
    rarity_rank = None
    pvf_probs = None
    llp_sel = {}
    twin_sel = {}
    withheld = {}
    for n, k in enumerate(keys):
        mod = "EO" if "/EO/" in k else "IR"
        s = site[stem(k)]
        gray = cv2.imread(path(k), cv2.IMREAD_GRAYSCALE)
        if cache:
            quads, score, p90 = cache[k]["quads"], cache[k]["scores"], cache[k]["p90"]
        else:
            objs = unet_pass(models[mod], gray, mod, cfg, args.device) if gray is not None else []
            quads = [o["points"] for o in objs]
            score = [o["anom_score"] for o in objs]
            if ref is not None:
                quads, score = align_to_index(ref[k]["quads"], quads, score, align_stats)
            p90 = None
            if mod == "EO" and quads:
                p90 = crack_scale_p90(models["EO"][0], gray, quads, cfg, args.device)
            new_cache[k] = {"quads": quads, "scores": score, "p90": p90}
        anom = [False] * len(quads)
        prio = [None] * len(quads)
        reasons = None
        no_twin = [False] * len(quads)
        no_solar = [False] * len(quads)

        if mod == "EO" and quads:
            c = cfg["crack"]
            anom = [sc > c["unet_threshold"] for sc in score]
            if s in c["scale_rescore"]["sites"] and p90 is not None:
                anom = [a or v > c["scale_rescore"]["threshold"] for a, v in zip(anom, p90)]
            if c.get("siblings"):
                c["siblings"] = json.load(open(c["siblings"])) if isinstance(c["siblings"], str) else c["siblings"]
                for pt in c["siblings"].get(k, []):
                    anom = [a or cv2.pointPolygonTest(np.float32(q), tuple(pt), False) >= 0 for a, q in zip(anom, quads)]
            label, keep_twin, reason = "crack", c["keep_solar_twin"], crack_by_frame.get(k, txt["crack"])
        elif quads:
            h = cfg["hotspot"]["new_site" if s == "new" else "old_site"]
            alt = h.get("alt_reason")
            reasons = [txt["hotspot"]] * len(quads)
            skip = h.get("skip_frames_mod")
            if skip and int(stem(k).split("_")[-1]) % skip["mod"] == skip["rem"]:
                quads_to_scan = []
            else:
                quads_to_scan = quads
            ntt = h.get("no_twin_top_dot")

            def top_dot(q):
                sdc = h.get("sat_dot") or {}
                c, _, cy = sat_dot_contrast(gray, q, sat=sdc.get("sat", 245), ring=sdc.get("ring", 3),
                                            max_frac=sdc.get("max_frac", 0.08), return_pos=True)
                return c is not None and cy < ntt["cy"]

            def has_dot(q):
                sdc = h.get("sat_dot") or {}
                return sat_dot_contrast(gray, q, sat=sdc.get("sat", 245), ring=sdc.get("ring", 3),
                                        max_frac=sdc.get("max_frac", 0.08)) is not None

            zone_skipped = 0
            for i, q in enumerate(quads_to_scan):
                if h.get("unet_threshold") is not None and score[i] > h["unet_threshold"] \
                        and not (h.get("unet_requires_dot") and not has_dot(q)):
                    anom[i] = True
                    prio[i] = (0, -score[i])
                    if ntt and top_dot(q):
                        no_twin[i] = True
                    continue
                if hot_blob(gray, q, **hb) is not None:
                    cst = blob_contrast(gray, q, **hb)
                    if cst is not None and cst >= h["blob_min_contrast"] and h.get("blob_requires_dot"):
                        sdc = h.get("sat_dot") or {}
                        if sat_dot_contrast(gray, q, sat=sdc.get("sat", 245), ring=sdc.get("ring", 3),
                                            max_frac=sdc.get("max_frac", 0.08)) is None:
                            cst = None
                    if cst is not None and cst >= h["blob_min_contrast"]:
                        anom[i] = True
                        prio[i] = (1 if cst >= 101 else 2, -cst)
                        if alt and cst < alt["below_contrast"]:
                            reasons[i] = alt["text"]
                        if ntt and top_dot(q):
                            no_twin[i] = True
                        continue
                tb = h.get("tiny_blob")
                if tb:
                    kw = dict(hb, min_frac=tb["min_frac"], max_frac=tb["max_frac"])
                    if hot_blob(gray, q, **hb) is None and hot_blob(gray, q, **kw) is not None:
                        cst = blob_contrast(gray, q, **kw)
                        if cst is not None and cst >= tb["min_contrast"]:
                            anom[i] = True
                            prio[i] = (7, -cst)
                            continue
                sd = h.get("sat_dot")
                if sd:
                    cst, cx, cy, elong = sat_dot_contrast(gray, q, sat=sd["sat"], ring=sd["ring"],
                                                          max_frac=sd["max_frac"], return_shape=True)
                    if cst is not None and sd.get("max_elong") is not None and elong >= sd["max_elong"]:
                        continue
                    sz = sd.get("skip_zone")
                    if sz and cst is not None and sz["cx"][0] <= cx < sz["cx"][1] and cy >= sz["cy_min"]:
                        if cst >= sd["min_contrast"]:
                            zone_skipped += 1
                        continue
                    floor = sd["min_contrast"]
                    rb = sd.get("right_band")
                    if rb and cst is not None and cx is not None and cx >= rb["min_cx"]:
                        floor = min(floor, rb["min_contrast"])
                    if cst is not None and cst >= floor:
                        if sd.get("skip_top_cy") is not None and cy < sd["skip_top_cy"] \
                                and not (sd.get("top_right_cx") is not None and cx >= sd["top_right_cx"]):
                            continue
                        anom[i] = True
                        prio[i] = (3 if (cy < 0.2 and cx >= 0.7) else 4 if cst >= 30 else 5 if cst >= 25 else 6, -cst)
                        band = sd.get("no_twin_band")
                        if band and band[0] <= cst < band[1]:
                            no_twin[i] = True
            it = h.get("ism_topk")
            if it:
                rec = ism[it["probs"]][k]
                assert len(rec) == len(quads) and all(
                    np.allclose(r["points"], q) for r, q in zip(rec, quads)), k
                rest = sorted((i for i in range(len(quads)) if not anom[i]), key=lambda i: rec[i]["p"][0])
                for i in rest[:it["k"]]:
                    anom[i] = True
            im = h.get("ism_min")
            if im:
                rec = {json.dumps(r["points"]): r["p"] for r in ism[im["probs"]].get(k, [])}
                for i, q in enumerate(quads):
                    p = rec.get(json.dumps(q))
                    if not anom[i] and p is not None and 1 - p[0] >= im["min_anomaly"]:
                        anom[i] = True
            cb = (h.get("sat_dot") or {}).get("crowded_band")
            if cb and sum(anom) + zone_skipped >= cb["min_flags"]:
                sdc = h["sat_dot"]
                for i, q in enumerate(quads_to_scan):
                    if anom[i]:
                        continue
                    cst, cx, cy = sat_dot_contrast(gray, q, sat=sdc["sat"], ring=sdc["ring"], max_frac=sdc["max_frac"],
                                                   return_pos=True)
                    if cst is None or cy < sdc.get("skip_top_cy", 0.0):
                        continue
                    sz = sdc.get("skip_zone")
                    if sz and sz["cx"][0] <= cx < sz["cx"][1] and cy >= sz["cy_min"]:
                        continue
                    if (cx >= 0.7 and cst >= cb["right_min_contrast"]) or \
                            (0.3 <= cx < 0.7 and cst >= cb["mid_min_contrast"]):
                        anom[i] = True
                        prio[i] = (8, -cst)
            rd = h.get("rarity_drop")
            if rd:
                if rarity_rank is None:
                    Rz = np.load(rd["path"])
                    rarity_rank = {(str(kk), int(ii)): float(rr) for kk, ii, rr in zip(Rz["keys"], Rz["idx"], Rz["rank"])}
                for i in range(len(quads)):
                    if anom[i] and rarity_rank.get((k, i), 1.0) < rd["max_rank"]:
                        anom[i] = False
                        no_twin[i] = False
            ra = h.get("rarity_add")
            nt = h.get("no_twin_rarity")
            if (ra or nt) and rarity_rank is None:
                Rz = np.load((ra or nt)["path"])
                rarity_rank = {(str(kk), int(ii)): float(rr) for kk, ii, rr in zip(Rz["keys"], Rz["idx"], Rz["rank"])}
            if nt:
                for i in range(len(quads)):
                    if anom[i] and rarity_rank.get((k, i), 0.0) >= nt["min_rank"]:
                        no_twin[i] = True
            tmb = h.get("twin_measure_band")
            if tmb:
                if rarity_rank is None:
                    Rz = np.load(tmb["path"])
                    rarity_rank = {(str(kk), int(ii)): float(rr) for kk, ii, rr in zip(Rz["keys"], Rz["idx"], Rz["rank"])}
                for i in range(len(quads)):
                    if anom[i] and tmb["lo"] <= rarity_rank.get((k, i), -1.0) < tmb["hi"]:
                        no_twin[i] = True
            if ra:
                if pvf_probs is None:
                    pv = json.load(open(ra["pvf10"]))
                    ci = pv["classes"].index(ra["class"])
                    pvf_probs = {(kk, ii): o["p"][ci] for kk, v in pv["frames"].items() for ii, o in enumerate(v)}
                for i in range(len(quads)):
                    if not anom[i] and rarity_rank.get((k, i), 0.0) >= ra["min_rank"] \
                            and pvf_probs.get((k, i), 0.0) >= ra["min_p"]:
                        anom[i] = True
                        prio[i] = (9, -rarity_rank[(k, i)])
            rad = h.get("rarity_add_dots")
            if rad:
                if rarity_rank is None:
                    Rz = np.load(rad["path"])
                    rarity_rank = {(str(kk), int(ii)): float(rr) for kk, ii, rr in zip(Rz["keys"], Rz["idx"], Rz["rank"])}
                sdc = h["sat_dot"]
                for i, q in enumerate(quads_to_scan):
                    if anom[i] or rarity_rank.get((k, i), 0.0) < rad["min_rank"]:
                        continue
                    cst, cx, cy = sat_dot_contrast(gray, q, sat=sdc["sat"], ring=sdc["ring"], max_frac=sdc["max_frac"],
                                                   return_pos=True)
                    if cst is not None and cx >= rad["min_cx"]:
                        anom[i] = True
                        prio[i] = (10, -rarity_rank[(k, i)])
            def apply_twin_lists():
                for tl in h.get("twin_lists") or []:
                    if (tl["path"], tl["list"]) not in twin_sel:
                        twin_sel[(tl["path"], tl["list"])] = {(kk, ii) for kk, ii in json.load(open(tl["path"]))[tl["list"]]}
                    for i in range(len(quads)):
                        if anom[i] and (k, i) in twin_sel[(tl["path"], tl["list"])]:
                            no_twin[i] = not tl["twin"]
            apply_twin_lists()
            lsel = h.get("llp_select")
            for ls in (lsel if isinstance(lsel, list) else [lsel] if lsel else []):
                add_key = ls.get("add_key", "add")
                if (ls["path"], add_key) not in llp_sel:
                    L = json.load(open(ls["path"]))
                    llp_sel[(ls["path"], add_key)] = ({(kk, ii) for kk, ii, _ in L["drop"]},
                                                      {(kk, ii): pp for kk, ii, pp in L[add_key]})
                drops, adds = llp_sel[(ls["path"], add_key)]
                drop_solar = ls.get("drop_solar", "keep")
                add_solar = ls.get("add_solar", "none" if ls.get("add_no_solar") else "rule")
                for i in range(len(quads)):
                    if ls.get("drop") and anom[i] and (k, i) in drops:
                        anom[i] = False
                        if drop_solar == "keep":
                            no_solar[i] = no_solar[i] or no_twin[i]
                        no_twin[i] = False
                    elif ls.get("add") and not anom[i] and (k, i) in adds:
                        anom[i] = True
                        prio[i] = (11, -adds[(k, i)])
                        no_twin[i] = add_solar == "none" or (add_solar == "rule" and nt is not None
                                                             and rarity_rank.get((k, i), 0.0) >= nt["min_rank"])
            apply_twin_lists()
            for sl in h.get("solar_drop_lists") or []:
                if (sl["path"], sl["list"]) not in twin_sel:
                    twin_sel[(sl["path"], sl["list"])] = {(kk, ii) for kk, ii, *_ in json.load(open(sl["path"]))[sl["list"]]}
                for i in range(len(quads)):
                    if not anom[i] and (k, i) in twin_sel[(sl["path"], sl["list"])]:
                        no_solar[i] = True
                        withheld.setdefault(k, []).append(quads[i])
            smd = h.get("solar_measure_dots")
            if smd:
                if rarity_rank is None:
                    Rz = np.load(smd["path"])
                    rarity_rank = {(str(kk), int(ii)): float(rr) for kk, ii, rr in zip(Rz["keys"], Rz["idx"], Rz["rank"])}
                sdc = h["sat_dot"]; zz = smd.get("skip_zone")
                for i, q in enumerate(quads_to_scan):
                    if anom[i] or rarity_rank.get((k, i), 0.0) < smd["min_rank"]:
                        continue
                    cst, cx, cy = sat_dot_contrast(gray, q, sat=sdc["sat"], ring=sdc["ring"], max_frac=sdc["max_frac"],
                                                   return_pos=True)
                    if cst is None or cx >= smd["max_cx"] or (cy < smd["skip_top_cy"] and cx < 0.7):
                        continue
                    if zz and zz["cx"][0] <= cx < zz["cx"][1] and cy >= zz["cy_min"]:
                        continue
                    no_solar[i] = True
            sp = (h.get("sat_dot") or {}).get("sparse_drop")
            if sp and sum(anom) + zone_skipped < sp["min_flags"]:
                for i in range(len(quads)):
                    if anom[i] and prio[i] is not None and prio[i][0] in sp["tiers"]:
                        anom[i] = False
                        no_twin[i] = False
            cap = h.get("frame_cap")
            if cap and sum(anom) > cap:
                ranked = sorted((i for i in range(len(quads)) if anom[i]), key=lambda i: prio[i] or (9, 0))
                for i in ranked[cap:]:
                    anom[i] = False
                    no_twin[i] = False
            label, keep_twin, reason = "hotspot", cfg["hotspot"]["keep_solar_twin"], txt["hotspot"]
            if args.dump_flags is not None:
                for i in range(len(quads)):
                    if anom[i]:
                        flags_dump.append({"key": k, "site": s, "i": i, "prio": list(prio[i]) if prio[i] else None,
                                           "frame_flags": int(sum(anom)), "no_twin": bool(no_twin[i])})
        else:
            label, keep_twin, reason = None, True, None

        reasons = reasons or [reason] * len(quads)
        recs = [{"label": label, "points": q, "reason": r} for q, a, r in zip(quads, anom, reasons) if a]
        recs += [{"label": "solar_panel", "points": q} for q, a, nt, ns in zip(quads, anom, no_twin, no_solar)
                 if ((keep_twin and not nt) or not a) and not (ns and not a)]
        sub[k] = recs
        if n % 200 == 0:
            print(f"{n}/{len(keys)} {k} [{s}] panels {len(quads)} anomalies {sum(anom)}", flush=True)

    ft = cfg["hotspot"]["old_site"].get("frame_topk")
    if ft:
        probs = {}
        for key, recs in json.load(open(ft["probs"]))["frames"].items():
            for r in recs:
                probs[(key, json.dumps(r["points"]))] = 1 - r["p"][0]
        frames = [(max(probs[(k, json.dumps(o["points"]))] for o in v if o["label"] == "hotspot"), k)
                  for k, v in sub.items() if "/IR/" in k and site[stem(k)] == "old"
                  and any(o["label"] == "hotspot" for o in v)]
        ranked = sorted(frames, reverse=True)
        if ft.get("keep") == "lowest":
            ranked = ranked[::-1]
        keep = {k for _, k in ranked[:ft["top"]]}
        for _, k in frames:
            hot = {json.dumps(o["points"]) for o in sub[k] if o["label"] == "hotspot"}
            if k not in keep:
                sub[k] = [o for o in sub[k] if o["label"] != "hotspot"]
            elif ft.get("no_twin"):
                sub[k] = [o for o in sub[k] if not (o["label"] == "solar_panel" and json.dumps(o["points"]) in hot)]
        print(f"old-site frames with hotspots: {len(frames)} -> kept {len(keep)}")

    ca = cfg["hotspot"]["old_site"].get("cls_add")
    if ca:
        rec = json.load(open(ca["probs"]))["frames"]
        skip = {(k, i) for k, i in json.load(open(ca["skip"]))["drop"]} if ca.get("skip") else set()
        band = {(k, i) for k, i in json.load(open(ca["add"]))["add"]} if ca.get("add") else set()
        skip -= band
        added = skipped = banded = 0
        for k in sub:
            if "/IR/" not in k or site[stem(k)] != "old" or k not in rec:
                continue
            quads_k = (cache or new_cache)[k]["quads"]
            assert len(quads_k) == len(rec[k]), k
            have = {json.dumps(o["points"]) for o in sub[k] if o["label"] == "hotspot"}
            for i, o in enumerate(rec[k]):
                if o["p"] >= ca["min_p"] and (k, i) in skip:
                    skipped += 1
                elif (o["p"] >= ca["min_p"] or (k, i) in band) and json.dumps(quads_k[i]) not in have:
                    sub[k].insert(0, {"label": "hotspot", "points": quads_k[i], "reason": txt["hotspot"]})
                    added += 1
                    banded += o["p"] < ca["min_p"]
        print(f"cls_add: {added} old-site hotspots added" + (f", {skipped} skipped (physical-module decision)" if skip else "")
              + (f", {banded} of them band views below the threshold" if band else ""))

    ch = cfg["hotspot"]["old_site"].get("crack_hot")
    if ch:
        added = 0
        for k, i, _ in json.load(open(ch["path"]))["add"]:
            q = (cache or new_cache)[k]["quads"][i]
            if json.dumps(q) not in {json.dumps(o["points"]) for o in sub[k] if o["label"] == "hotspot"}:
                sub[k].insert(0, {"label": "hotspot", "points": q, "reason": txt["hotspot"]})
                added += 1
        print(f"crack_hot: {added} old-site hotspots added")

    frame_quads_of = {k: list(cache[k]["quads"] if cache else new_cache[k]["quads"]) for k in sub}
    sm = cfg.get("split_merged")
    if sm:
        from split_merged import split_merged
        for k, recs in sub.items():
            if ("/EO/" in k and "EO" not in sm["modalities"]) or ("/IR/" in k and "IR" not in sm["modalities"]) \
                    or site[stem(k)] not in sm.get("sites", ("new", "old")):
                continue
            quads = frame_quads_of[k]
            anomaly = {json.dumps(o["points"]) for o in recs if o["label"] != "solar_panel"}
            parts = {}
            for i, q in split_merged(quads, ratio=sm.get("ratio", 1.6)):
                parts.setdefault(i, []).append(q)
            new_recs, new_quads = [], []
            for o in recs:
                key = json.dumps(o["points"])
                idx = next((i for i, q in enumerate(quads) if json.dumps(q) == key), None)
                if o["label"] == "solar_panel" and idx is not None and len(parts[idx]) > 1 and key not in anomaly:
                    new_recs += [{"label": "solar_panel", "points": p} for p in parts[idx]]
                else:
                    new_recs.append(o)
            for i, q in enumerate(quads):
                new_quads += parts[i] if (len(parts[i]) > 1 and json.dumps(q) not in anomaly) else [q]
            sub[k], frame_quads_of[k] = new_recs, new_quads

    snap = cfg.get("mask_snap")
    if snap:
        from mask_snap import snap_quads
        for k, recs in sub.items():
            par = snap.get("EO" if "/EO/" in k else "IR")
            if not par or not recs or site[stem(k)] not in par.get("sites", ("new", "old")):
                continue
            frame_quads = frame_quads_of[k]
            snapped = snap_quads(cv2.imread(path(k)), frame_quads, thr=par["thr"], grow=par["grow"],
                                 min_black=par.get("min_black", 0.0))
            lookup = {json.dumps(q): s for q, s in zip(frame_quads, snapped)}
            labels = par.get("labels")
            for o in recs:
                if labels is None or o["label"] in labels:
                    o["points"] = lookup.get(json.dumps(o["points"]), o["points"])

    sm_specs = cfg.get("solar_measure")
    for sm in (sm_specs if isinstance(sm_specs, list) else [sm_specs] if sm_specs else []):
        rec = json.load(open(sm["probs"]))["frames"]
        sm_skip = {(k, i) for k, i in json.load(open(sm["skip"]))["drop"]} if sm.get("skip") else set()
        sm_add = {(k, i) for k, i in json.load(open(sm["add"]))["add"]} if sm.get("add") else set()
        sm_skip -= sm_add
        dropped = 0
        for k, recs in sub.items():
            if "/IR/" not in k or site[stem(k)] not in sm.get("sites", ("old", "new")) or k not in rec:
                continue
            quads_k = (cache or new_cache)[k]["quads"]
            assert len(quads_k) == len(rec[k]), k
            drop = {json.dumps(quads_k[i]) for i, o in enumerate(rec[k])
                    if (sm["min_p"] <= o["p"] < sm.get("max_p", float("inf")) and (k, i) not in sm_skip) or (k, i) in sm_add}
            keep = [o for o in recs if not (o["label"] == "solar_panel" and json.dumps(o["points"]) in drop)]
            dropped += len(recs) - len(keep)
            sub[k] = keep
        print(f"solar_measure: {dropped} solar_panel boxes dropped")

    ls = cfg.get("label_scale")
    if ls:
        for recs in sub.values():
            for o in recs:
                f = ls.get(o["label"], 1.0)
                if f != 1.0:
                    cx = sum(p[0] for p in o["points"]) / len(o["points"])
                    cy = sum(p[1] for p in o["points"]) / len(o["points"])
                    o["points"] = [[round(cx + (x - cx) * f, 2), round(cy + (y - cy) * f, 2)]
                                   for x, y in o["points"]]

    ys = cfg.get("yolo_split")
    if ys:
        from yolo_split import merged_replacements
        raw = json.load(open(ys["path"]))
        split_n = added = hot_n = 0
        hot = ys.get("hot")
        rkey = lambda q: tuple(tuple(round(float(v), 2) for v in pt) for pt in q)
        hot_p = {(kk, rkey(r["points"])): r["p"] for kk, rows in json.load(open(hot["probs"]))["frames"].items()
                 for r in rows} if hot else {}
        reps = {}
        for k, recs in sub.items():
            m = "EO" if "/EO/" in k else "IR"
            if m not in ys.get("modalities", ["IR"]) or site[stem(k)] not in ys.get("sites", ["old", "new"]) or k not in raw:
                continue
            quads_k = (cache or new_cache)[k]["quads"]
            rep = merged_replacements(quads_k, raw[k]["quads"], raw[k]["conf"], nms=ys.get("nms", 0.3),
                                      grid=ys.get("grid", False), lattice_fit=ys.get("lattice", False),
                                      snap=ys.get("snap"), min_rel=ys.get("min_rel", 0.4))
            if rep:
                reps[k] = rep
        avg = {}
        if ys.get("average"):
            from far_average import average_split
            avg, st = average_split(reps, lambda kk: site[stem(kk)], ys["average"])
            print("yolo_split average: " + ", ".join(f"{nm} {n} matched, offset ({o[0]:+.2f}, {o[1]:+.2f}), size x{z:.4f}"
                                                     for nm, (o, z, n) in st.items()) + f" -> {len(avg)} boxes averaged")
        for k, recs in sub.items():
            rep = reps.get(k)
            if not rep:
                continue
            m = "EO" if "/EO/" in k else "IR"
            quads_k = (cache or new_cache)[k]["quads"]
            f = ys.get("rescale", {}).get(site[stem(k)], {}).get(m, 1.0)
            idx = {json.dumps(q): i for i, q in enumerate(quads_k)}
            new_recs, new_hot = [], []
            for o in recs:
                i = idx.get(json.dumps(o["points"]))
                if o["label"] == "solar_panel" and i in rep:
                    for n, q0 in enumerate(rep[i]):
                        q = avg.get((k, i, n), q0)
                        cx = sum(p[0] for p in q) / len(q); cy = sum(p[1] for p in q) / len(q)
                        pts = [[round(cx + (x - cx) * f, 2), round(cy + (y - cy) * f, 2)] for x, y in q]
                        if hot and hot_p.get((k, rkey(q0)), 0.0) >= hot["min_p"]:
                            new_hot.append({"label": "hotspot", "points": pts, "reason": txt["hotspot"]})
                            hot_n += 1
                            if not hot.get("twin", False):
                                continue
                        new_recs.append({"label": "solar_panel", "points": pts})
                    split_n += 1; added += len(rep[i]) - 1
                else:
                    new_recs.append(o)
            sub[k] = new_hot + new_recs
        print(f"yolo_split: {split_n} merged solar_panel boxes replaced (+{added} modules)"
              + (f", {hot_n} of them hotspot" if hot else ""))

    tq_specs = cfg.get("tta_quads")
    for tq in (tq_specs if isinstance(tq_specs, list) else [tq_specs] if tq_specs else []):
        tta = json.load(open(tq["path"]))
        swapped = 0
        rescale = tq.get("rescale")
        for k, recs in sub.items():
            m = "EO" if "/EO/" in k else "IR"
            if m not in tq.get("modalities", ["IR"]) or site[stem(k)] not in tq.get("sites", ["new", "old"]) or k not in tta:
                continue
            f = (rescale or {}).get(site[stem(k)], {}).get(m, 1.0)
            idx = {json.dumps(q): i for i, q in enumerate((cache or new_cache)[k]["quads"])}
            for o in recs:
                i = idx.get(json.dumps(o["points"]))
                if o["label"] in tq.get("labels", ["solar_panel"]) and i is not None and tta[k][i] is not None:
                    o["points"] = tta[k][i]
                    if f != 1.0:
                        cx = sum(p[0] for p in o["points"]) / len(o["points"])
                        cy = sum(p[1] for p in o["points"]) / len(o["points"])
                        o["points"] = [[round(cx + (x - cx) * f, 2), round(cy + (y - cy) * f, 2)] for x, y in o["points"]]
                    swapped += 1
        print(f"tta_quads: {swapped} boxes redrawn ({tq['path']})")

    ms = cfg.get("mask_snap")
    if ms:
        from mask_snap import snap_quads
        snapped = 0
        for k, recs in sub.items():
            m = "EO" if "/EO/" in k else "IR"
            if m not in ms["modalities"] or site[stem(k)] not in ms["sites"]:
                continue
            quads_k = (cache or new_cache)[k]["quads"]
            if not quads_k:
                continue
            bgr = cv2.imread(os.path.join(args.test_root, k.split("/", 1)[1]))
            new_q = snap_quads(bgr, quads_k, thr=ms.get("thr", 15), grow=ms.get("grow", 0), min_black=ms.get("min_black", 0.0))
            idx = {json.dumps(q): i for i, q in enumerate(quads_k)}
            for o in recs:
                i = idx.get(json.dumps(o["points"]))
                if o["label"] in ms["labels"] and i is not None and new_q[i] is not quads_k[i]:
                    o["points"] = new_q[i]
                    snapped += 1
        print(f"mask_snap: {snapped} boxes refitted")

    qs = cfg.get("quad_scale")
    if qs:
        for k, recs in sub.items():
            m = "EO" if "/EO/" in k else "IR"
            per_site = qs.get(site[stem(k)]) if isinstance(qs.get("new", qs.get("old")), dict) else qs
            f_site = (per_site or {}).get(m, 1.0)
            labels = (per_site or {}).get("labels")
            by_label = (per_site or {}).get("by_label") or {}
            for o in recs:
                if o["label"] in by_label and m in by_label[o["label"]]:
                    f = by_label[o["label"]][m]
                elif labels is not None and o["label"] not in labels:
                    continue
                else:
                    f = f_site
                if f == 1.0:
                    continue
                cx = sum(p[0] for p in o["points"]) / len(o["points"])
                cy = sum(p[1] for p in o["points"]) / len(o["points"])
                o["points"] = [[round(cx + (x - cx) * f, 2), round(cy + (y - cy) * f, 2)]
                               for x, y in o["points"]]

    qsh = cfg.get("quad_shift")
    if qsh:
        shifted = 0
        for k, recs in sub.items():
            m = "EO" if "/EO/" in k else "IR"
            per = (qsh.get(site[stem(k)]) or {}).get(m) or {}
            for o in recs:
                if o["label"] in per:
                    dx, dy, *sc = per[o["label"]]
                    big = per.get(o["label"] + "_big")
                    if big and max(p[0] for p in o["points"]) - min(p[0] for p in o["points"]) >= big["min_w"]:
                        dx, dy, *sc = big["shift"]
                    if sc:
                        cx = sum(p[0] for p in o["points"]) / len(o["points"])
                        cy = sum(p[1] for p in o["points"]) / len(o["points"])
                        o["points"] = [[cx + (x - cx) * sc[0], cy + (y - cy) * sc[1]] for x, y in o["points"]]
                    ins = per.get(o["label"] + "_inset")
                    if ins:
                        xs, ys = [p[0] for p in o["points"]], [p[1] for p in o["points"]]
                        cx, cy, fx, fy = sum(xs) / len(xs), sum(ys) / len(ys), 1 - ins[0] / (max(xs) - min(xs)), 1 - ins[1] / (max(ys) - min(ys))
                        o["points"] = [[cx + (x - cx) * fx, cy + (y - cy) * fy] for x, y in o["points"]]
                    o["points"] = [[round(x + dx, 2), round(y + dy, 2)] for x, y in o["points"]]
                    shifted += 1
        print(f"quad_shift: {shifted} boxes moved")

    sr = cfg.get("size_reg")
    if sr:
        from PIL import Image
        from edge_snap import move_edges
        sib = cfg["crack"].get("siblings") or {}
        for g in sr["groups"]:
            members, calibrated = [], []
            for k, recs in sub.items():
                if site[stem(k)] not in g["sites"] or ("EO" if "/EO/" in k else "IR") not in g["modalities"]:
                    continue
                W, H = None, None
                for o in recs:
                    if o["label"] not in g["labels"] or len(o["points"]) != 4:
                        continue
                    q = np.array(o["points"], float)
                    if W is None:
                        W, H = Image.open(os.path.join(args.test_root, os.path.relpath(k, "test"))).size
                    a = (np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))) / 2
                    b = (np.hypot(*(q[2] - q[1])) + np.hypot(*(q[3] - q[0]))) / 2
                    if min(a, b) < g["max_short"] and q[:, 0].min() >= 1 and q[:, 1].min() >= 1 and q[:, 0].max() <= W - 1 and q[:, 1].max() <= H - 1:
                        members.append((o, q, a, b))
                        if k not in sib:
                            calibrated.append((a, b))
            short = float(np.exp(np.mean([np.log(min(a, b)) for a, b in calibrated])))
            long_ = float(np.exp(np.mean([np.log(max(a, b)) for a, b in calibrated])))
            for o, q, a, b in members:
                da = g["alpha"] * ((short if a <= b else long_) - a); db = g["alpha"] * ((long_ if a <= b else short) - b)
                o["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in move_edges(q, [db / 2, da / 2, db / 2, da / 2])]
            print(f"size_reg {'+'.join(g['labels'])}: {len(members)} boxes toward {short:.1f} x {long_:.1f}, alpha {g['alpha']}")

    gs = cfg.get("grid_snap")
    if gs:
        snapped = 0
        for k, recs in sub.items():
            m = "EO" if "/EO/" in k else "IR"
            per = (gs.get(site[stem(k)]) or {}).get(m) or {}
            for o in recs:
                if o["label"] in per:
                    g = per[o["label"]]
                    (px, py), st = (g["phase"], g["step"]) if isinstance(g, dict) else (g, 1.0)
                    o["points"] = [[round(round((x - px) / st) * st + px, 4), round(round((y - py) / st) * st + py, 4)]
                                   for x, y in o["points"]]
                    snapped += 1
        print(f"grid_snap: {snapped} boxes snapped")

    isp = cfg.get("instance_split")
    if isp:
        from instance_split import load_raw, split_box, valid
        for g in isp["groups"]:
            a, b = (load_raw(p) for p in g["sources"])
            merged = pieces = 0
            for k in sub:
                if site[stem(k)] not in g["sites"] or ("EO" if "/EO/" in k else "IR") not in g["modalities"]:
                    continue
                ia, ib = valid(a.get(k, [])), valid(b.get(k, []))
                solar = [o for o in sub[k] if o["label"] == "solar_panel" and len(o["points"]) == 4]
                for o in solar:
                    new = split_box(o["points"], [p["points"] for p in solar if p is not o], ia, ib)
                    if new is None:
                        continue
                    sub[k].remove(o)
                    sub[k] += [{**o, "points": [[round(x, 2), round(y, 2)] for x, y in q]} for q in new]
                    merged += 1; pieces += len(new)
            print(f"instance_split {'+'.join(g['sites'])} {'+'.join(g['modalities'])}: {merged} merged boxes -> {pieces}")

    br = cfg.get("box_repair")
    if br:
        from PIL import Image
        from black_fill import rects
        from box_repair import double_boxes, join_pairs
        from instance_split import load_raw
        for g in br["groups"]:
            dets = [load_raw(p) for p in g["sources"]]
            joined = doubled = 0
            for k, recs in sub.items():
                if site[stem(k)] not in g["sites"] or ("EO" if "/EO/" in k else "IR") not in g["modalities"]:
                    continue
                solar = [o for o in recs if o["label"] == "solar_panel" and len(o["points"]) == 4]
                if len(solar) < 6:
                    continue
                W, H = Image.open(os.path.join(args.test_root, os.path.relpath(k, "test"))).size
                boxes = [np.array(rects(d.get(k, []))).reshape(-1, 4) for d in dets]
                pairs = join_pairs([o["points"] for o in solar], boxes, W, H)
                for i, j, q in pairs:
                    solar[i]["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in q]
                    recs.remove(solar[j])
                solar = [o for o in recs if o["label"] == "solar_panel" and len(o["points"]) == 4]
                for i, new in reversed(double_boxes([o["points"] for o in solar], W, H, boxes, g.get("min_votes", 0))):
                    recs.remove(solar[i])
                    recs += [{**solar[i], "points": [[round(x, 2), round(y, 2)] for x, y in q]} for q in new]
                    doubled += 1
                joined += len(pairs)
            print(f"box_repair {'+'.join(g['sites'])} {'+'.join(g['modalities'])}: {joined} pairs joined, {doubled} boxes cut")

    sl = cfg.get("frame_slant")
    if sl:
        from edge_snap import arrays, frame_slant, slant_quad
        for g in sl["groups"]:
            frames = 0; lean = []
            for k, recs in sub.items():
                if site[stem(k)] not in g["sites"] or ("EO" if "/EO/" in k else "IR") not in g["modalities"]:
                    continue
                todo = [o for o in recs if o["label"] in g["labels"] and len(o["points"]) == 4]
                if not todo:
                    continue
                lum = cv2.imread(os.path.join(args.test_root, os.path.relpath(k, "test"))).max(axis=2).astype(np.float32)
                quads = [o["points"] for o in todo]
                fa, fb = frame_slant(lum, quads)
                moved = False
                for idx in arrays(lum, quads):
                    a, b = frame_slant(lum, [quads[i] for i in idx], min_edges=(4, 3))
                    a = (fa or 0.0) if a is None else a
                    b = (fb or 0.0) if b is None else b
                    if a or b:
                        moved = True; lean.append((abs(a), abs(b)))
                        for i in idx:
                            todo[i]["points"] = [[round(x, 2), round(y, 2)] for x, y in slant_quad(quads[i], a, b)]
                frames += moved
            m = np.median(lean, axis=0) if lean else (0, 0)
            print(f"frame_slant {'+'.join(g['labels'])} {'+'.join(g['sites'])} {'+'.join(g['modalities'])}: {len(lean)} arrays in {frames} "
                  f"frames lean, median {np.degrees(m[0]):.2f} and {np.degrees(m[1]):.2f} deg")

    class FrameLum(Mapping):
        """Frame luminance (max over B, G, R as float32), read from disk on access; only the last frame is kept in memory."""

        def __init__(self, keys):
            self.ks = list(keys)
            self.last = (None, None)

        def __getitem__(self, k):
            if self.last[0] != k:
                self.last = (k, cv2.imread(os.path.join(args.test_root, os.path.relpath(k, "test"))).max(axis=2).astype(np.float32))
            return self.last[1]

        def __iter__(self):
            return iter(self.ks)

        def __len__(self):
            return len(self.ks)

    def run_frame_size_cal(groups, where):
        from frame_size_cal import calibrate
        pending = []
        for g in groups:
            keys = [k for k in sub if site[stem(k)] in g["sites"] and ("EO" if "/EO/" in k else "IR") in g["modalities"]]
            meas = {k: [o["points"] for o in sub[k] if o["label"] in g["measure_labels"] and len(o["points"]) == 4] for k in keys}
            idx = {k: [i for i, o in enumerate(sub[k]) if o["label"] in g["labels"] and len(o["points"]) == 4] for k in keys}
            moved, st = calibrate(FrameLum(keys), meas, {k: [sub[k][i]["points"] for i in idx[k]] for k in keys},
                                  kappa=g.get("kappa", 0.8), min_edges=g.get("min_edges", 6), unit=g.get("unit", "frame"),
                                  skip_black=g.get("skip_black", False))
            pending.append((idx, moved))
            print(f"frame_size_cal{' ' + where if where else ''} {'+'.join(g['labels'])} {'+'.join(g['sites'])} {'+'.join(g['modalities'])}: "
                  f"{st['boxes']} boxes in {st['frames']} frames from {st['edges']} black-boundary edges, kappa {g.get('kappa', 0.8)}, "
                  f"move median {st['median_move']:.3f} p90 {st['p90_move']:.3f} px; side means removed {st['recentred']}")
        for idx, moved in pending:
            for k, qs in moved.items():
                for i, q in zip(idx[k], qs):
                    sub[k][i]["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in q]

    early = [g for g in (cfg.get("frame_size_cal") or {}).get("groups", []) if g.get("stage") == "before_edge_snap"]
    if early:
        run_frame_size_cal(early, "before edge_snap")

    es = cfg.get("edge_snap")
    if es:
        from edge_snap import edge_shifts, edge_sides, refine_quads
        frames_img = {}
        for g in es["groups"]:
            members = [(k, o) for k, recs in sub.items() for o in recs
                       if o["label"] in g["labels"] and site[stem(k)] in g["sites"]
                       and ("EO" if "/EO/" in k else "IR") in g["modalities"] and len(o["points"]) == 4]
            if g.get("max_w"):
                members = [(k, o) for k, o in members if max(p[0] for p in o["points"]) - min(p[0] for p in o["points"]) < g["max_w"]]
            if not members:
                continue
            for k, _ in members:
                if k not in frames_img:
                    frames_img[k] = cv2.imread(os.path.join(args.test_root, os.path.relpath(k, "test"))).max(axis=2).astype(np.float32)
            sib = (cfg["crack"].get("siblings") or {}) if "crack" in g["labels"] else {}
            per = {}
            for k, o in members:
                if k in sib:
                    continue
                for sd, x in zip(edge_sides(o["points"]), edge_shifts(frames_img[k], o["points"])):
                    if x is not None:
                        per.setdefault(sd, []).append(x)
            off = {sd: -float(np.median(v)) for sd, v in per.items()}
            if os.environ.get("EDGE_SNAP_OFFSETS"):
                print("edge_snap exact offsets", "+".join(g["labels"]), "+".join(g["sites"]), "+".join(g["modalities"]), json.dumps(off))
            if g.get("offsets"):
                off = {sd: float(v) for sd, v in g["offsets"].items()}
            sh = [x for v in per.values() for x in v]
            moved = 0
            for k, o in members:
                free = k in sib and "sibling_deadband" in g
                new = refine_quads(None, [o["points"]], offset=off, alpha=g["alpha"], lum=frames_img[k],
                                   deadband=g["sibling_deadband"] if free else g.get("deadband", 0.0),
                                   max_shift=g.get("sibling_max_shift", 2.0) if free else 2.0)[0]
                if new is not o["points"]:
                    o["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in new]
                    moved += 1
            print(f"edge_snap {'+'.join(g['labels'])} {'+'.join(g['sites'])} {'+'.join(g['modalities'])}: {len(sh)} outer "
                  f"edges, offsets " + " ".join(f"{sd} {v:+.3f}" for sd, v in sorted(off.items())) +
                  f", alpha {g['alpha']}: {moved} of {len(members)} boxes refitted")
        del frames_img  # several GB of float32 frames; not used after this step

    et = cfg.get("edge_tilt")
    if et:
        from edge_snap import tilt_quad
        for g in et["groups"]:
            moved = total = 0
            for k, recs in sub.items():
                if site[stem(k)] not in g["sites"] or ("EO" if "/EO/" in k else "IR") not in g["modalities"]:
                    continue
                todo = [o for o in recs if o["label"] in g["labels"] and len(o["points"]) == 4]
                if not todo:
                    continue
                lum = cv2.imread(os.path.join(args.test_root, os.path.relpath(k, "test"))).max(axis=2).astype(np.float32)
                for o in todo:
                    total += 1
                    q = tilt_quad(lum, o["points"], alpha=g["alpha"])
                    if q is not o["points"]:
                        o["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in q]
                        moved += 1
            print(f"edge_tilt {'+'.join(g['labels'])} {'+'.join(g['sites'])} {'+'.join(g['modalities'])}: {moved} of {total} boxes turned")

    fs = cfg.get("frame_snap")
    if fs:
        from edge_snap import frame_snap
        for g in fs["groups"]:
            moved = 0
            for k, recs in sub.items():
                if site[stem(k)] not in g["sites"] or ("EO" if "/EO/" in k else "IR") not in g["modalities"]:
                    continue
                lum = cv2.imread(os.path.join(args.test_root, os.path.relpath(k, "test"))).max(axis=2).astype(np.float32)
                for o in recs:
                    if o["label"] in g["labels"] and len(o["points"]) == 4:
                        q, m = frame_snap(o["points"], lum, t=g["t"])
                        if m:
                            o["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in q]
                            moved += 1
            print(f"frame_snap {'+'.join(g['labels'])} {'+'.join(g['sites'])} {'+'.join(g['modalities'])}: {moved} boxes moved")

    bf = cfg.get("black_fill")
    if bf:
        from black_fill import fill_boxes, rects
        from instance_split import load_raw
        for g in bf["groups"]:
            dets = [load_raw(p) for p in g["sources"]]
            added = frames = 0
            for k, recs in sub.items():
                if site[stem(k)] not in g["sites"] or ("EO" if "/EO/" in k else "IR") not in g["modalities"]:
                    continue
                lum = cv2.imread(os.path.join(args.test_root, os.path.relpath(k, "test"))).max(axis=2)
                quads = [o["points"] for o in recs]
                size = None
                if quads:
                    w, h = np.median([[np.ptp(np.array(q)[:, 0]), np.ptp(np.array(q)[:, 1])] for q in quads], axis=0)
                    size = lambda along_x, w=float(w), h=float(h): w if along_x else h
                new = fill_boxes(lum, quads + withheld.get(k, []), rects([q for d in dets for q in d.get(k, [])]), size=size)
                recs += [{"label": "solar_panel", "points": [[round(x, 2), round(y, 2)] for x, y in q]} for q in new]
                added += len(new); frames += bool(new)
            print(f"black_fill {'+'.join(g['sites'])} {'+'.join(g['modalities'])}: {added} boxes in {frames} frames")

    sc = cfg.get("seam_close")
    if sc:
        from lattice_fit import close_seams, even_seams
        for g in sc["groups"]:
            fit = even_seams if g.get("even") else close_seams
            n = 0
            for k, recs in sub.items():
                if site[stem(k)] not in g["sites"] or ("EO" if "/EO/" in k else "IR") not in g["modalities"]:
                    continue
                objs = [o for o in recs if o["label"] in g["labels"] and len(o["points"]) == 4]
                for o, q in zip(objs, fit([o["points"] for o in objs], g["alpha"], g["max_gap"])):
                    o["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in q]
                    n += 1
            print(f"seam_close {'+'.join(g['labels'])} {'+'.join(g['sites'])} {'+'.join(g['modalities'])}: {n} boxes, alpha {g['alpha']}")

    xf = cfg.get("xframe")
    if xf:
        from PIL import Image
        from xframe import fuse
        pairs = json.load(open(xf["pairs"]))
        shapes = {k: Image.open(os.path.join(args.test_root, os.path.relpath(k, "test"))).size[::-1] for k in sub}
        quads = {k: [o["points"] if len(o["points"]) == 4 else None for o in recs] for k, recs in sub.items()}
        for g in xf["groups"]:
            inside = lambda k: site[stem(k)] in g["sites"] and ("EO" if "/EO/" in k else "IR") in g["modalities"]
            want = {k: [inside(k) and o["label"] in g["labels"] for o in recs] for k, recs in sub.items()}
            moved = fuse(quads, want, {k: v for k, v in pairs.items() if inside(k)}, shapes, g["lambda"], g.get("fit", "global"))
            for k, m in moved.items():
                for i, q in m.items():
                    sub[k][i]["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in q]
            print(f"xframe {'+'.join(g['labels'])} {'+'.join(g['sites'])} {'+'.join(g['modalities'])}: "
                  f"{sum(map(len, moved.values()))} boxes in {len(moved)} frames, lambda {g['lambda']}, {g.get('fit', 'global')}")

    fsc = cfg.get("frame_size_cal")
    if fsc:
        late = [g for g in fsc["groups"] if g.get("stage") != "before_edge_snap"]
        if late:
            run_frame_size_cal(late, "")

    if cfg.get("clip_to_image"):
        from PIL import Image
        from shapely.geometry import box as frame_box
        from kit_tiou import poly as kit_poly
        clipped = 0
        for k, recs in sub.items():
            W = H = None
            for o in recs:
                xs = [p[0] for p in o["points"]]; ys = [p[1] for p in o["points"]]
                if W is None:
                    W, H = Image.open(os.path.join(args.test_root, os.path.relpath(k, "test"))).size
                if min(xs) >= 0 and min(ys) >= 0 and max(xs) <= W and max(ys) <= H:
                    continue
                c = kit_poly(o["points"]).intersection(frame_box(0, 0, W, H))
                if c.is_empty or c.geom_type != "Polygon" or c.area <= 0:
                    continue
                pts = [[round(min(max(float(x), 0.0), W), 2), round(min(max(float(y), 0.0), H), 2)]
                       for x, y in list(c.exterior.coords)[:-1]]
                if len(pts) >= 3:
                    o["points"] = pts
                    clipped += 1
        print(f"clip_to_image: {clipped} boxes clipped to the frame")

    dd = cfg.get("dedup")
    if dd:
        from kit_tiou import poly as kit_poly
        dropped = 0
        for k, recs in sub.items():
            kept, keep_polys = [], {}
            for o in recs:
                if o["label"] in dd["labels"]:
                    p = kit_poly(o["points"])
                    prev = keep_polys.setdefault(o["label"], [])
                    if any(p.intersects(q) and p.intersection(q).area / max(p.union(q).area, 1e-9) >= dd["min_iou"] for q in prev):
                        dropped += 1
                        continue
                    prev.append(p)
                kept.append(o)
            sub[k] = kept
        print(f"dedup {'+'.join(dd['labels'])}: {dropped} near-identical boxes dropped (IoU >= {dd['min_iou']})")

    if ref is not None:
        st = align_stats
        print(f"U-Net rerun in the module index of {args.ref_cache}: {st['matched']} of {st['index']} modules matched "
              f"one-to-one (IoU >= 0.5; corners identical {st['identical']}, within 1 px {st['within_1px']}), "
              f"{st['covered']} covered by a differently cut quad, {st['absent']} not found (score 0); "
              f"{st['outside']} of {st['rerun']} rerun quads outside the index")
    if args.cache and not cache:
        json.dump(new_cache, open(args.cache, "w"))
        print("cache ->", args.cache)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(sub, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    if args.dump_flags is not None:
        json.dump(flags_dump, open(args.dump_flags, "w"))
    tot = {lab: sum(o["label"] == lab for v in sub.values() for o in v) for lab in ("solar_panel", "crack", "hotspot")}
    print(f"{tot} -> {args.out}")


if __name__ == "__main__":
    main()
