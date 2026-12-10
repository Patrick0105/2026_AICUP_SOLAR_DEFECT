"""Learning from label proportions: per-module hotspot scores from grouped score measurements."""
from __future__ import annotations

import argparse
import collections
import functools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import scipy.sparse
from scipy.optimize import minimize

HOT = [
    ("warm modules (added)", "2026-10-09/03_strong_both_sites_nocrack_text", 0.32645, "2026-10-10/01_warm_panels_crossmodal_text", 0.30500),
    ("warm-module dots (added)", "2026-10-10/03_best_combo_sample_text_crack09", 0.32645, "2026-10-11/01_warmdots_newsentence", 0.34634),
    ("ISM-adapted top modules (added)", "2026-10-11/01_warmdots_newsentence", 0.34634, "2026-10-11/02_ism_adapted_sampletext", 0.33557),
    ("68.7-101 blobs (removed)", "2026-10-09/03_strong_both_sites_nocrack_text", 0.32645, "2026-10-10/02_top_contrast_sample_text", 0.29032),
    ("dots 25-30 (added)", "2026-10-12/03_oldsite_low39", 0.40718, "2026-10-13/01_twocause_text", 0.43673),
    ("right dots 20-25 (added)", "2026-10-13/01_twocause_text", 0.43673, "2026-10-13/02_rightdots20", 0.45780),
    ("blobs without dot (removed)", "2026-10-13/02_rightdots20", 0.45780, "2026-10-13/03_blob_needs_dot", 0.49265),
    ("U-Net without dot (removed)", "2026-10-13/03_blob_needs_dot", 0.49265, "2026-10-14/01_unetdot_pianggao", 0.50202),
    ("top-right dots (added)", "2026-10-14/01_unetdot_pianggao", 0.50202, "2026-10-14/03_oldshrink_topright", 0.51712),
    ("cap 8 per frame (removed)", "2026-10-14/03_oldshrink_topright", 0.51712, "2026-10-16/01_cap8_oldsplit", 0.49145),
    ("crowded weak dots (added)", "2026-10-14/03_oldshrink_topright", 0.51712, "2026-10-16/02_crowded_ablate", 0.52353),
    ("junction box (removed)", "2026-10-17/02_besttext_oldsolar", 0.52353, "2026-10-17/03_skip_bottom_jbox", 0.55023),
    ("rarity < 0.5 (removed)", "2026-10-17/03_skip_bottom_jbox", 0.55023, "2026-10-18/01_rarity_twins", 0.56924),
    ("rarity 0.5-0.7 (removed)", "2026-10-18/01_rarity_twins", 0.56924, "2026-10-18/03_rarity07_twin07", 0.58616),
    ("right faint dots (added)", "2026-10-18/03_rarity07_twin07", 0.58616, "2026-10-19/01_rightdots_cracktext", 0.58883),
    ("rarity 0.7-0.8 (removed)", "2026-10-19/02_oldcls_measureleft", 0.59460, "2026-10-19/03_rarity08_twin0885", 0.60479),
    ("rarity 0.8-0.85 (removed)", "2026-10-19/03_rarity08_twin0885", 0.60479, "2026-10-20/01_rarity085_measureold", 0.60131),
    ("LLP 10-21c adds (added)", "2026-10-21/02_oldrule_off_twinmeasure", 0.62669, "2026-10-21/03_llp_adds_nearmeasure", 0.62764),
    ("LLP 10-22 near-adds (added)", "2026-10-21/03_llp_adds_nearmeasure", 0.62764, "2026-10-22/01_nearadd_xviewmeasure", 0.63150),
    ("cross-view siblings of the 10-20 drops (removed)", "2026-10-22/01_nearadd_xviewmeasure", 0.63150, "2026-10-22/02_sibdrop_twinmeasure", 0.62865),
    ("LLP 10-25 next tier (added)", "2026-10-24/03_newrectavg", 0.63844, "2026-10-25/03_llpnext_2yolo_2obb", 0.62422),
    ("LLP 10-27 adds (added)", "2026-10-26/03_nounet_oldeo_crack14", 0.64102, "2026-10-27/02_oldhot5_llpadd_eonounet_crackmeo", 0.64363),
    ("LLP 10-27b adds and near-adds (added)", "2026-10-27/02_oldhot5_llpadd_eonounet_crackmeo", 0.64363, "2026-10-27/03_llpnear_irnounet_crack13", 0.63109),
]
HOT_FIXED = [
    ("top-row dots (removed)", "2026-10-11/03_warmdots_sampletext", "2026-10-12/01_threeprobes", 0.0),
]
ROUNDS = [
    ("LLP 10-20 round (hotspot)", "2026-10-20/02_oldhot_unshrink_twin8590", 0.60542, "2026-10-20/03_llp_reselect", 0.61936),
    ("LLP 10-21 round (hotspot)", "2026-10-20/03_llp_reselect", 0.61936, "2026-10-21/01_llp_round2", 0.61529),
]
SOLAR_BANDS = [
    ("rarity >= 0.9 twins (solar)", "2026-10-18/01_rarity_twins", (0.9, 1.01), 0.72),
    ("rarity 0.7-0.9 twins (solar)", "2026-10-18/03_rarity07_twin07", (0.7, 0.9), 0.36),
    ("rarity 0.8-0.85 twins (solar)", "2026-10-19/03_rarity08_twin0885", (0.8, 0.85), 0.34),
    ("rarity 0.85-0.9 twins (solar)", "2026-10-20/02_oldhot_unshrink_twin8590", (0.85, 0.9), 0.48),
]
SOLAR_DIFFS = [
    ("dots 30-40, not top row (solar)", "2026-10-11/03_warmdots_sampletext", "2026-10-12/01_threeprobes", "lost", 0.42),
    ("top-row dots of blob/U-Net flags (solar)", "2026-10-12/03_oldsite_low39", "2026-10-13/01_twocause_text", "lost", 0.51),
    ("left/middle dots, unflagged (solar)", "2026-10-19/01_rightdots_cracktext", "2026-10-19/02_oldcls_measureleft", "lost", 0.30),
    ("LLP 10-20 adds (solar)", "2026-10-20/02_oldhot_unshrink_twin8590", "2026-10-20/03_llp_reselect", "lost", 0.68),
    ("LLP 10-21 drops without twin (solar)", "2026-10-20/03_llp_reselect", "2026-10-21/01_llp_round2", "gained", 0.47),
    ("LLP 10-21b below break-even, twin removed (solar)", "2026-10-20/03_llp_reselect", "2026-10-21/02_oldrule_off_twinmeasure", "lost", 0.35),
    ("LLP 10-21c near-adds (solar)", "2026-10-21/02_oldrule_off_twinmeasure", "2026-10-21/03_llp_adds_nearmeasure", "lost", 0.43),
    ("cross-view candidates, unflagged (solar)", "2026-10-21/03_llp_adds_nearmeasure", "2026-10-22/01_nearadd_xviewmeasure", "lost", 0.29),
]
SOLAR_LISTS = [
    ("structural cross-view siblings (solar)", "outputs/ir/siblings_1022.json", "twin_measure", "2026-10-22/02_sibdrop_twinmeasure", 0.47),
]
FRAME = ("frame_dots", "frame_rule_flags", "tier_crowded")
CLASSIFIERS = ("hot_cls_logit",)
PLACE = ("frame_x", "frame_y", "brightness")
TIERS = {"tier_unet": (0,), "tier_blob_101": (1,), "tier_blob_69": (2,), "tier_dot": (3, 4, 5, 6), "tier_crowded": (8,)}
CROSSVIEW = ("cv_rarity", "cv_rarity_colour", "cv_has_dot", "cv_contrast", "cv_hotcls", "cv_rule", "cv_views")
EMBED = tuple(f"emb_pc{c}" for c in range(8))
MORPH = ("sat_frac", "sat_parts", "peak", "module_px", "sharpness", "border_dist")
EOFEAT = ("eo_ok", "eo_mean", "eo_std", "eo_bright", "eo_dark", "eo_sat", "eo_spot_bright", "eo_spot_dark",
          "eo_unet", "eo_rarity")
SKIPS = {"all": (), "no frame": FRAME, "no classifiers": CLASSIFIERS, "no place": PLACE,
         "no frame/classifiers": FRAME + CLASSIFIERS, "no frame/classifiers/place": FRAME + CLASSIFIERS + PLACE,
         "no crossview": CROSSVIEW, "no place/crossview": PLACE + CROSSVIEW, "no frame/crossview": FRAME + CROSSVIEW,
         "no embedding": EMBED, "no crossview/embedding": CROSSVIEW + EMBED, "no place/crossview/embedding": PLACE + CROSSVIEW + EMBED,
         "no morph": MORPH, "no morph/embedding": MORPH + EMBED,
         "no eo": EOFEAT, "no eo/frame": EOFEAT + FRAME, "no eo/crossview": EOFEAT + CROSSVIEW,
         "no dino": ("dino_logit",), "no dino/hot_cls": ("dino_logit", "hot_cls_logit"), "no hot_cls": ("hot_cls_logit",),
         "no area": ("area_b", "area_single"),
         "no attn": ("attn_logit",), "no vlm": ("vlm_logit",), "no attn/vlm": ("attn_logit", "vlm_logit"),
         "no idrank": ("idrank",),
         "no view": ("view_r", "view_aspect", "view_skew", "view_tilt"),
         "no fish/zoom": ("view_fish", "view_zoom"),
         "no iso": ("iso_b250", "iso_b200", "iso_b128", "iso_b64", "iso_core"),
         "no prb": ("prb_hot",),
         "no id bins": tuple(f"id_bin{b}" for b in range(1, 16)) + ("id_pos",),
         "no pvf": ("pvf_hot_cell", "pvf_junction_box_heat", "pvf_healthy_panel", "pvf_shadow", "pvf_debris_cover",
                    "pvf_bottom_dirt", "pvf_substring_open_circuit")}
CAP = 0.95


class Index:

    def __init__(self, cache, site):
        self.site = site
        self.keys = sorted(k for k in cache if "/IR/" in k and site[os.path.basename(k)] == "new")
        self.quads = {k: cache[k]["quads"] for k in self.keys}
        self.ids, self.where = [], {}
        for k in self.keys:
            for i, q in enumerate(cache[k]["quads"]):
                self.where[(k, json.dumps(q))] = len(self.ids); self.ids.append((k, i))
        self.pos = {kid: j for j, kid in enumerate(self.ids)}

    @functools.lru_cache(maxsize=None)
    def _upload(self, upload):
        return json.load(open(f"outputs/{upload}.json", encoding="utf-8"))

    def locate(self, k, pts):
        j = self.where.get((k, json.dumps(pts)))
        if j is not None:
            return j
        c = np.mean(pts, 0)
        d = [float(np.hypot(*(np.mean(q, 0) - c))) for q in self.quads[k]]
        i = int(np.argmin(d))
        q = np.array(self.quads[k][i], float)
        if d[i] > 0.35 * min(np.ptp(q[:, 0]), np.ptp(q[:, 1])):
            raise KeyError(f"no module near the box {pts} in {k}")
        return self.pos[(k, i)]

    def boxes(self, upload, label):
        d = self._upload(upload)
        s = {self.locate(k, o["points"]) for k, v in d.items()
             if "/IR/" in k and self.site[os.path.basename(k)] == "new" for o in v if o["label"] == label}
        return s, sum(o["label"] == label for v in d.values() for o in v)


class Group(collections.namedtuple("Group", "name idx coef y w")):

    def value(self, p):
        return float((self.coef * p[self.idx]).sum())


def mean_group(name, members, y):
    idx = np.array(sorted(members), int)
    return Group(name, idx, np.full(len(idx), 1.0 / max(len(idx), 1)), float(y), float(len(idx)))


def measured_groups(ix, rank, G, quality, until="9999"):
    groups = []
    for name, fa, f1a, fb, f1b in HOT:
        if fb[:13] > until:
            continue
        (sa, na), (sb, nb) = ix.boxes(fa, "hotspot"), ix.boxes(fb, "hotspot")
        diff = (sb - sa) if nb > na else (sa - sb)
        assert len(diff) == abs(nb - na) and not ((sa - sb) if nb > na else (sb - sa)), name
        Sa, Sb = f1a * (na + G) / 2, f1b * (nb + G) / 2
        groups.append(mean_group(name, diff, (Sb - Sa) / (nb - na)))
    for name, fa, fb, y in HOT_FIXED:
        if fb[:13] > until:
            continue
        (sa, _), (sb, _) = ix.boxes(fa, "hotspot"), ix.boxes(fb, "hotspot")
        groups.append(mean_group(name, sa - sb, y))
    for name, fa, f1a, fb, f1b in ROUNDS:
        if fb[:13] > until:
            continue
        (sa, na), (sb, nb) = ix.boxes(fa, "hotspot"), ix.boxes(fb, "hotspot")
        added, dropped = sorted(sb - sa), sorted(sa - sb)
        assert len(added) - len(dropped) == nb - na, name
        m = len(added) + len(dropped)
        dS = f1b * (nb + G) / 2 - f1a * (na + G) / 2
        groups.append(Group(name, np.array(added + dropped, int),
                            np.array([1.0 / m] * len(added) + [-1.0 / m] * len(dropped)), float(dS / m), float(m)))
    for name, up, (lo, hi), share in SOLAR_BANDS:
        if up[:13] > until:
            continue
        s, _ = ix.boxes(up, "hotspot")
        groups.append(mean_group(name, [j for j in s if lo <= rank[j] < hi], share * quality))
    for name, fa, fb, way, share in SOLAR_DIFFS:
        if fb[:13] > until:
            continue
        (sa, _), (sb, _) = ix.boxes(fa, "solar_panel"), ix.boxes(fb, "solar_panel")
        groups.append(mean_group(name, (sa - sb) if way == "lost" else (sb - sa), share * quality))
    for name, path, key, up, share in SOLAR_LISTS:
        if up[:13] > until:
            continue
        groups.append(mean_group(name, [ix.pos[(k, i)] for k, i, *_ in json.load(open(path))[key]], share * quality))
    return groups


def features(ix, cache, rank, test_root, views_path="outputs/ir/module_views_new.json", embed_pcs=False, morph=False,
             eo_path=None, extra_cls=(), area_path=None, frame_bins=0):
    n = len(ix.ids)
    Zc = np.load("outputs/ir/embed_hotcls_color.npz")
    from eval_rarity import rarity_rank
    rc = rarity_rank(Zc["emb"], [str(k) for k in Zc["keys"]])
    rank_c = np.zeros(n)
    for j, (k, i) in enumerate(zip(Zc["keys"], Zc["idx"])):
        rank_c[ix.pos[(str(k), int(i))]] = rc[j]
    dots = {(r["key"], r["i"]): r for r in json.load(open("outputs/ir/dots_new_1017c.json"))}
    hc = json.load(open("outputs/ir/hot_cls_test.json"))["frames"]
    F = collections.OrderedDict((f, np.zeros(n)) for f in (
        "rarity", "rarity_colour", "has_dot", "dot_contrast", "dot_right", "dot_top", "dot_bottom", "dot_cx", "dot_cy",
        "unet", *CLASSIFIERS, *FRAME, *PLACE, *(MORPH if morph else ())))
    rule_flags = collections.Counter()
    for f in json.load(open("outputs/ir/flags_1017c.json")):
        if f["site"] == "new":
            rule_flags[f["key"]] = f["frame_flags"]
    frame_dots = collections.Counter(r["key"] for r in dots.values())
    for k in ix.keys:
        gray = cv2.imread(os.path.join(test_root, k), cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape
        means = []
        for q in cache[k]["quads"]:
            qa = np.array(q, np.int32)
            x0, y0 = np.clip(qa.min(0), 0, None); x1, y1 = qa.max(0) + 1
            m = np.zeros((max(y1 - y0, 1), max(x1 - x0, 1)), np.uint8); cv2.fillPoly(m, [qa - [x0, y0]], 1)
            sub = gray[y0:y1, x0:x1]; m = m[:sub.shape[0], :sub.shape[1]]
            means.append(float(sub[m > 0].mean()) if m.any() else 0.0)
        med = float(np.median(means)) if means else 0.0
        if morph:
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            for i, q in enumerate(cache[k]["quads"]):
                j = ix.pos[(k, i)]
                qa = np.array(q, np.int32)
                x0, y0 = np.clip(qa.min(0), 0, None); x1, y1 = qa.max(0) + 1
                m = np.zeros((max(y1 - y0, 1), max(x1 - x0, 1)), np.uint8); cv2.fillPoly(m, [qa - [x0, y0]], 1)
                sub = gray[y0:y1, x0:x1]; m = m[:sub.shape[0], :sub.shape[1]]
                px = sub[m > 0]
                sat = ((sub >= 245) & (m > 0)).astype(np.uint8)
                F["sat_frac"][j] = float(sat.sum()) / max(int(m.sum()), 1)
                F["sat_parts"][j] = float(cv2.connectedComponents(sat)[0] - 1) if sat.any() else 0.0
                F["peak"][j] = float(px.max() - np.median(px)) if px.size else 0.0
                F["module_px"][j] = float(np.log1p(m.sum()))
                F["sharpness"][j] = np.log1p(sharp)
                c = qa.mean(0)
                F["border_dist"][j] = float(min(c[0], c[1], w - c[0], h - c[1]) / max(w, h))
        for i, q in enumerate(cache[k]["quads"]):
            j = ix.pos[(k, i)]; d = dots.get((k, i))
            F["rarity"][j] = rank[j]; F["rarity_colour"][j] = rank_c[j]
            if d:
                F["has_dot"][j] = 1; F["dot_contrast"][j] = d["c"]; F["dot_cx"][j] = d["cx"]; F["dot_cy"][j] = d["cy"]
                F["dot_right"][j] = float(d["cx"] >= 0.7); F["dot_top"][j] = float(d["cy"] < 0.2)
                F["dot_bottom"][j] = float(d["cy"] >= 0.8 and 0.3 <= d["cx"] < 0.7)
            F["unet"][j] = cache[k]["scores"][i]
            p = min(max(hc[k][i]["p"], 1e-4), 1 - 1e-4); F["hot_cls_logit"][j] = np.log(p / (1 - p))
            F["frame_dots"][j] = frame_dots[k]; F["frame_rule_flags"][j] = rule_flags[k]
            F["brightness"][j] = means[i] - med
            c = np.array(q).mean(0); F["frame_x"][j] = c[0] / w; F["frame_y"][j] = c[1] / h
    F["rarity^2"] = F["rarity"] ** 2
    F["rarity*has_dot"] = F["rarity"] * F["has_dot"]
    F["dot_top_right"] = F["dot_top"] * F["dot_right"]
    F["dot_top_leftmid"] = F["dot_top"] * (1 - F["dot_right"])
    for name, tiers in TIERS.items():
        F[name] = np.zeros(n)
    for f in json.load(open("outputs/ir/flags_1017c.json")):
        if f["site"] == "new" and f["prio"]:
            for name, tiers in TIERS.items():
                if f["prio"][0] in tiers:
                    F[name][ix.pos[(f["key"], f["i"])]] = 1
    if views_path and os.path.exists(views_path):
        rule = sum(F[t] for t in TIERS).clip(0, 1)
        others = [[] for _ in range(n)]
        for key, lst in json.load(open(views_path)).items():
            k, i = key.rsplit("|", 1)
            others[ix.pos[(k, int(i))]] = [ix.pos[(kk, jj)] for kk, jj, _ in lst]
        for name, src, with_self in (("cv_rarity", "rarity", True), ("cv_rarity_colour", "rarity_colour", True),
                                     ("cv_has_dot", "has_dot", False), ("cv_contrast", "dot_contrast", True),
                                     ("cv_hotcls", "hot_cls_logit", True)):
            F[name] = np.array([F[src][([j] if with_self else []) + o].mean() if o else F[src][j]
                                for j, o in enumerate(others)])
        F["cv_rule"] = np.array([rule[o].mean() if o else rule[j] for j, o in enumerate(others)])
        F["cv_views"] = np.log1p([len(o) for o in others])
    if area_path:
        cl = json.load(open(area_path)); cnt = collections.Counter(cl.values())
        big = [c for c, _ in cnt.most_common(2)]
        F["area_b"] = np.array([float(cl[k] == big[1]) for k, _ in ix.ids])
        F["area_single"] = np.array([float(cnt[cl[k]] == 1) for k, _ in ix.ids])
    if frame_bins:
        num = np.array([int(os.path.basename(k).split("_")[1][:3]) for k, _ in ix.ids])
        edges = np.linspace(1, 697, frame_bins + 1)
        for b in range(1, frame_bins):
            F[f"id_bin{b}"] = ((num >= edges[b]) & (num < edges[b + 1])).astype(float)
        F["id_pos"] = (num - 1) / 695.0
    for name, path in extra_cls:
        fr = json.load(open(path))["frames"]
        F[name] = np.zeros(n)
        for k in ix.keys:
            for i, o in enumerate(fr[k]):
                pp = min(max(o["p"], 1e-4), 1 - 1e-4)
                F[name][ix.pos[(k, i)]] = np.log(pp / (1 - pp))
    if eo_path:
        eo = json.load(open(eo_path))["modules"]
        for name in EOFEAT:
            F[name] = np.zeros(n)
        for key, f in eo.items():
            k, i = key.rsplit("|", 1)
            j = ix.pos[(k, int(i))]
            F["eo_ok"][j] = 1.0
            for name in EOFEAT[1:]:
                F[name][j] = f[name]
    if embed_pcs:
        E = np.zeros((n, Zc["emb"].shape[1]), np.float32)
        for j, (k, i) in enumerate(zip(Zc["keys"], Zc["idx"])):
            E[ix.pos[(str(k), int(i))]] = Zc["emb"][j]
        E = E - E.mean(0)
        _, _, Vt = np.linalg.svd(E[::4], full_matrices=False)
        pcs = E @ Vt[:len(EMBED)].T
        for c, name in enumerate(EMBED):
            F[name] = pcs[:, c]
    return F


def design(F, skip=()):
    names = [f for f in F if f not in skip]
    X = np.stack([F[f] for f in names], 1)
    return (X - X.mean(0)) / (X.std(0) + 1e-9), names


def fit(Xs, groups, lam, gradient="analytic"):
    sizes = np.array([g.w for g in groups])
    ys = np.array([g.y for g in groups])
    if gradient == "numeric":
        def loss(wb):
            p = CAP / (1 + np.exp(-(Xs @ wb[:-1] + wb[-1])))
            means = np.array([g.value(p) for g in groups])
            return (sizes * (means - ys) ** 2).sum() / sizes.sum() + lam * 1e-3 * (wb[:-1] ** 2).sum()
        return minimize(loss, np.zeros(Xs.shape[1] + 1), method="L-BFGS-B").x
    M = scipy.sparse.csr_matrix((np.concatenate([g.coef for g in groups]),
                                 (np.concatenate([np.full(len(g.idx), gi) for gi, g in enumerate(groups)]),
                                  np.concatenate([g.idx for g in groups]))),
                                shape=(len(groups), Xs.shape[0]))
    W = sizes.sum()

    def loss_grad(wb):
        sg = 1 / (1 + np.exp(-(Xs @ wb[:-1] + wb[-1])))
        r = M @ (CAP * sg) - ys
        dz = (M.T @ (2 * sizes * r / W)) * CAP * sg * (1 - sg)
        return ((sizes * r ** 2).sum() / W + lam * 1e-3 * (wb[:-1] ** 2).sum(),
                np.concatenate([Xs.T @ dz + 2 * lam * 1e-3 * wb[:-1], [dz.sum()]]))
    return minimize(loss_grad, np.zeros(Xs.shape[1] + 1), jac=True, method="L-BFGS-B",
                    options={"maxiter": 5000}).x


def predict(Xs, wb):
    return CAP / (1 + np.exp(-(Xs @ wb[:-1] + wb[-1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--test-root", default="9_30_test_set")
    ap.add_argument("--best", default="outputs/BEST_submission.json")
    ap.add_argument("--best-hot-f1", type=float, default=0.60542)
    ap.add_argument("--margin", type=float, default=0.04, help="distance from the break-even the variant mean must keep")
    ap.add_argument("--groups-until", default="9999", help="only sets measured by uploads up to this one, e.g. 2026-10-20/02")
    ap.add_argument("--gradient", choices=("analytic", "numeric"), default="analytic")
    ap.add_argument("--base-lam", type=float, default=0.1,
                    help="L2 strength of the base model; 0.1 has the lowest leave-one-set-out error with the 10-20 sets "
                         "(0.065 vs 0.075 at 1.0); the 10-20 #03 run used 1.0")
    ap.add_argument("--lams", default="0.03,0.1,0.3,1.0", help="L2 strengths of the variants (10-20 #03: 0.3,1,3,10)")
    ap.add_argument("--validated", default=None, help="src/llp_validate.py output: use its best configurations as the "
                                                     "variants instead of the --lams grid")
    ap.add_argument("--top", type=int, default=12, help="how many validated configurations")
    ap.add_argument("--add-requires-dot", action="store_true",
                    help="no adds without a saturated dot (10-13: blobs and U-Net flags without one measured ~0%%)")
    ap.add_argument("--near-width", type=float, default=0.06,
                    help="'near_add' lists the unflagged modules (vetoes applied) this far below the break-even: the "
                         "next tier of adds, for a solar-column measurement")
    ap.add_argument("--no-drops", action="store_true",
                    help="selections measured so far: the model over-rates the flags it rates low (10-21 #01 drops "
                         "~37%% vs 0.19 predicted, 10-21 #02 ~35%% vs 0.27), and under-rates its adds (10-20 #03 ~65%% vs 0.43)")
    ap.add_argument("--no-views", action="store_true", help="without the cross-view features (runs before 10-22)")
    ap.add_argument("--embed-pcs", action="store_true", help="with the module embedding's leading principal components")
    ap.add_argument("--morph", action="store_true", help="with the hot-spot / view appearance features (MORPH)")
    ap.add_argument("--extra-cls", default=None, help="name=path,... of extra per-module scores as features (as llp_validate)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    site = json.load(open(args.sites))
    cache = json.load(open(args.cache))
    ix = Index(cache, site)
    n = len(ix.ids)
    R = np.load("outputs/ir/module_rarity_new.npz")
    rank = np.zeros(n)
    for k, i, r in zip(R["keys"], R["idx"], R["rank"]):
        rank[ix.pos[(str(k), int(i))]] = r
    F = features(ix, cache, rank, args.test_root, None if args.no_views else "outputs/ir/module_views_new.json",
                 args.embed_pcs, args.morph,
                 extra_cls=[tuple(x.split("=", 1)) for x in args.extra_cls.split(",")] if args.extra_cls else ())

    best = json.load(open(args.best, encoding="utf-8"))
    flagged = sorted({ix.locate(k, o["points"]) for k, v in best.items() if "/IR/" in k
                      and site[os.path.basename(k)] == "new" for o in v if o["label"] == "hotspot"})
    fl = np.zeros(n, bool); fl[flagged] = True
    n_all = sum(o["label"] == "hotspot" for v in best.values() for o in v)
    be = args.best_hot_f1 / 2
    U, GR = args.groups_until, args.gradient

    groups = measured_groups(ix, rank, 1550, 0.95, U)
    Xs, names = design(F)
    wb = fit(Xs, groups, args.base_lam, GR)
    pred = predict(Xs, wb)
    print("measured set                          size  measured  fitted  leave-one-out")
    loo = []
    for gi, g in enumerate(groups):
        pl = g.value(predict(Xs, fit(Xs, [x for j, x in enumerate(groups) if j != gi], args.base_lam, GR)))
        loo.append(pl - g.y)
        print(f"  {g.name:36s} {len(g.idx):5d}  {g.y:6.3f}  {g.value(pred):6.3f}  {pl:6.3f}")
    loo = np.array(loo)
    print(f"leave-one-out mean abs error {np.abs(loo).mean():.3f}, max {np.abs(loo).max():.3f}")
    order = np.argsort(-np.abs(wb[:-1]))
    print("largest weights:", ", ".join(f"{names[i]} {wb[i]:+.2f}" for i in order[:12]))

    variants = []
    if args.validated:
        skips = SKIPS
        for r in json.load(open(args.validated))["rows"][:args.top]:
            gs = measured_groups(ix, rank, r["G"], r["quality"], U)
            Xv, _ = design(F, skips[r["features"]])
            variants.append((f"lam {r['lam']} {r['features']} G {r['G']} q {r['quality']} (prospective error "
                             f"{r['mean_abs']:.3f})", predict(Xv, fit(Xv, gs, r["lam"], GR))))
    for lam in ([] if args.validated else map(float, args.lams.split(","))):
        for skip_name, skip in (("all", ()), ("no frame", FRAME), ("no classifiers", CLASSIFIERS), ("no place", PLACE)):
            for G, quality in ((1550, 0.9), (1550, 1.0), (1160, 1.0)):
                gs = measured_groups(ix, rank, G, quality, U)
                Xv, _ = design(F, skip)
                variants.append((f"lam {lam} {skip_name} G {G} q {quality}", predict(Xv, fit(Xv, gs, lam, GR))))
    P = np.stack([p for _, p in variants])
    pbar = P.mean(0)
    np.savez_compressed(os.path.splitext(args.out)[0] + "_variants.npz", P=P.astype(np.float32), flagged=fl,
                        keys=np.array([k for k, _ in ix.ids]), idx=np.array([i for _, i in ix.ids]),
                        names=np.array([v for v, _ in variants]))
    plain = [g for g in groups if (g.coef > 0).all()]
    under = [g for g in plain if abs(g.y - g.value(pred)) > 0.1]
    over = [g for g in plain if g.value(pred) - g.y > 0.1 or g.y < 0.05]
    print("not dropped from:", [g.name for g in under], "not added from:", [g.name for g in over])
    veto_drop = np.zeros(n, bool); veto_add = np.zeros(n, bool)
    for g in under:
        veto_drop[g.idx] = True
    for g in over:
        veto_add[g.idx] = True
    if args.add_requires_dot:
        veto_add |= F["has_dot"] == 0
    drop = fl & (pbar < be - args.margin) & ~veto_drop & (not args.no_drops)
    add = (~fl) & (pbar > be + args.margin) & ~veto_add
    print(f"{len(variants)} variants; break-even {be:.3f}, margin {args.margin}")
    for name, p in variants[::max(len(variants) // 8, 1)]:
        print(f"  {name:36s} drop {int((fl & (p < be)).sum()):4d} add {int(((~fl) & (p > be)).sum()):4d}")
    n_g = n_all + 1550
    for nm, sel, sign in (("drop", drop, -1), ("add", add, 1)):
        pm = P[:, sel].mean(1) if sel.any() else np.zeros(len(P))
        gain = sign * (2 * P[:, sel] - 2 * be).sum(1) / n_g
        print(f"{nm}: {sel.sum()} modules, mean predicted soft precision {pm.mean():.3f} (variants {pm.min():.3f}-"
              f"{pm.max():.3f}); hotspot F1 change {gain.mean():+.4f} (variants {gain.min():+.4f} to {gain.max():+.4f}, "
              f"positive in {(gain > 0).mean():.0%})")
        if sel.any():
            for f in ("rarity", "rarity_colour", "has_dot", "dot_contrast", "dot_right", "dot_top", "dot_bottom",
                      "hot_cls_logit", "frame_rule_flags", "frame_dots"):
                print(f"    {f:18s} mean {F[f][sel].mean():7.3f}  (flags {F[f][fl].mean():7.3f}, unflagged {F[f][~fl].mean():7.3f})")
            for g in groups:
                o = sel[g.idx].sum()
                if o:
                    print(f"    overlaps measured set {g.name!r}: {o} of {len(g.idx)} (measured {g.y:.3f})")
    json.dump({"names": names, "weights": wb.tolist(), "break_even": be,
               "groups": [{"name": g.name, "size": len(g.idx), "measured": g.y, "fitted": g.value(pred),
                           "leave_one_out": float(g.y + e)} for g, e in zip(groups, loo)],
               "loo_mean_abs_err": float(np.abs(loo).mean()), "variants": [v for v, _ in variants],
               "pred": {f"{k}|{i}": round(float(pred[j]), 4) for j, (k, i) in enumerate(ix.ids)},
               "margin": args.margin,
               "below_break_even": [[k, i, round(float(pbar[j]), 4)] for j, (k, i) in enumerate(ix.ids) if fl[j] and pbar[j] < be],
               "above_break_even": [[k, i, round(float(pbar[j]), 4)] for j, (k, i) in enumerate(ix.ids) if not fl[j] and pbar[j] > be],
               "drop": [[k, i, round(float(pbar[j]), 4)] for j, (k, i) in enumerate(ix.ids) if drop[j]],
               "add": [[k, i, round(float(pbar[j]), 4)] for j, (k, i) in enumerate(ix.ids) if add[j]],
               "near_add": [[k, i, round(float(pbar[j]), 4)] for j, (k, i) in enumerate(ix.ids)
                            if not fl[j] and not veto_add[j] and be - args.near_width <= pbar[j] <= be + args.margin
                            and not add[j]]},
              open(args.out, "w"))
    print("->", args.out)


if __name__ == "__main__":
    main()
