"""New-site hotspot flags that the PVF-10 fault-type classifier ensemble calls healthy."""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np
from scipy.optimize import minimize

from view_recal import flags_of

S = "outputs/work"
GROUPS = [
    ("cool A", "outputs/ir/cooldots_1118.json", "tier_a", 0.0), ("cool B", "outputs/ir/cooldots_1118.json", "tier_b", 0.0),
    ("direct_twin", "outputs/ir/twins_direct_1117.json", "minority_twin", 0.05),
    ("direct_bare", "outputs/ir/twins_direct_1117.json", "minority_bare", 0.30),
    ("hedged_min", "outputs/ir/twins_minority_1115.json", "hedged", 0.31),
    ("recal_add", "outputs/ir/llp_hotspot_recal_1116.json", "add", 0.35),
    ("unfl_high", "outputs/ir/twins_views_1116.json", "unflagged_high", 0.37),
    ("low_bare", "outputs/ir/llp_hotspot_recal_1116.json", "low_bare", 0.39),
    ("hedged_maj", "outputs/ir/twins_minority_1115.json", "hedged_majority", 0.51),
    ("bare_min", "outputs/ir/twins_minority_1115.json", "bare", 0.51),
    ("shell_twin", "outputs/ir/twins_shell_1117.json", "minority_twin", 0.54),
    ("shell_bare", "outputs/ir/twins_shell_1117.json", "minority_bare", 0.57),
    ("weak_bare", "outputs/ir/twins_weakdots_1116.json", "weak_bare", 0.58),
    ("saturated", "outputs/ir/twins_saturated_1117.json", "saturated_bare", 0.58),
    ("white27", "outputs/ir/twins_white_1118.json", "low_twin", 0.13), ("white98", "outputs/ir/twins_white_1118.json", "low_bare", 0.44),
    ("white_mid26", "outputs/ir/llp_hotspot_white_1119.json", "drop", 0.68),
    ("white_hi82", "outputs/ir/twins_white_1119.json", "high_twin", 0.46)]


def key(s):
    return s.rsplit("|", 1)[0], int(s.rsplit("|", 1)[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="the submission whose flags the list is written against")
    ap.add_argument("--probs", default="outputs/ir/hot_cls_test.json", help="the module quads, in the cache's order")
    ap.add_argument("--pvf", default="outputs/ir/pvf10_probs_new.json")
    ap.add_argument("--views", default="outputs/ir/module_views_new.json")
    ap.add_argument("--sites", default="outputs/ir/sites.json")
    ap.add_argument("--white", default=f"{S}/work1118/white.json", help="max min(B,G,R) per view (src/white_dot_lists.py)")
    ap.add_argument("--fit-flags", default=f"{S}/work1117/state2.json", help="the flags the groups' neighbour shares were read with")
    ap.add_argument("--cut", type=float, default=0.25)
    ap.add_argument("--keep-base", type=float, default=0.36, help="the break-even hotspot share of TIoU_hotspot")
    ap.add_argument("--split", help="an earlier drop list to split by the twin state its flags have in --sub")
    ap.add_argument("--lists-out", help="with --split: the flags without a twin, as a twin list {'bare': [[frame, index]]}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    probs = json.load(open(a.probs))["frames"]
    site = json.load(open(a.sites))
    keys = sorted(k for k in probs if site[os.path.basename(k)] == "new")
    if a.split:
        L = json.load(open(a.split)); cur = flags_of(json.load(open(a.sub)), probs, keys)
        twin = [d for d in L["drop"] if cur[(d[0], d[1])][1]]; bare = [d[:2] for d in L["drop"] if not cur[(d[0], d[1])][1]]
        assert all(cur[(d[0], d[1])][0] for d in L["drop"]), "a listed view is not flagged in --sub"
        json.dump({"_how": f"python src/pvf_healthy_lists.py --split {a.split} --sub {a.sub}", "drop": twin, "add": []}, open(a.out, "w"))
        json.dump({"_how": f"python src/pvf_healthy_lists.py --split {a.split} --sub {a.sub}", "bare": bare}, open(a.lists_out, "w"))
        print(f"{len(L['drop'])} listed: drop the {len(twin)} with a twin, {len(bare)} bare ones -> twin list")
        return
    white = {key(k): v["wmax"] for k, v in json.load(open(a.white)).items()}
    nb = collections.defaultdict(set)
    for kk, lst in json.load(open(a.views)).items():
        u = key(kk)
        for k2, i2, s in lst:
            v = (k2, int(i2))
            if s >= 0.5 and v != u:
                nb[u].add(v); nb[v].add(u)
    P = json.load(open(a.pvf)); ok = P["classes"].index("healthy panel")
    healthy = {}
    for k, objs in probs.items():
        cand = P["frames"].get(k) or []
        if not cand:
            continue
        C2 = np.array([np.asarray(o["points"], float).mean(0) for o in cand])
        for i, o in enumerate(objs):
            p = np.asarray(o["points"], float)
            if len(p) < 3:
                continue
            d = np.linalg.norm(C2 - p.mean(0), axis=1); j = int(np.argmin(d))
            e1, e2 = p[1] - p[0], p[2] - p[1]
            if d[j] < 0.3 * np.sqrt(abs(e1[0] * e2[1] - e1[1] * e2[0]) + 1e-6):
                healthy[(k, i)] = cand[j]["p"][ok]
    fit_flags = {key(k): f for k, f in json.load(open(a.fit_flags))["flag"].items()}
    mean_h = float(np.mean([healthy[u] for u, f in fit_flags.items() if f and u in healthy]))

    def feats(u, flags):
        w = white.get(u, 245.0); N = list(nb[u])
        share = np.mean([bool(flags.get(v, False)) if isinstance(flags, dict) else v in flags for v in N]) if N else 0.5
        return np.array([1.0, (w - 240) / 10, float(w >= 243), share - 0.5, float(len(N) >= 2), healthy.get(u, mean_h)])

    G = []
    for name, path, lst, share in GROUPS:
        us = [(x[0], int(x[1])) for x in json.load(open(path))[lst]]
        G.append((name, np.array([feats(u, fit_flags) for u in us]), share))

    def fit(cols):
        ys = np.array([g[2] for g in G]); ws = np.array([np.sqrt(len(g[1])) for g in G])

        def loss(b):
            pr = np.array([np.mean(1 / (1 + np.exp(-g[1][:, cols] @ b))) for g in G])
            return np.sum(ws * (pr - ys) ** 2) + 1e-3 * np.sum(b[1:] ** 2)
        return minimize(loss, np.zeros(len(cols)), method="L-BFGS-B").x

    base, full = [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5]
    b0, b1 = fit(base), fit(full)
    print("coef without P(healthy):", np.round(b0, 2), " with:", np.round(b1, 2))
    cur = flags_of(json.load(open(a.sub)), probs, keys)
    flags = {u for u, (f, _) in cur.items() if f}
    drop = []
    for u in sorted(flags):
        x = feats(u, flags)
        r0 = 1 / (1 + np.exp(-x[base] @ b0)); r1 = 1 / (1 + np.exp(-x[full] @ b1))
        if r1 < a.cut and r0 >= a.keep_base:
            drop.append((u, r0, r1, healthy.get(u)))
    tw = sum(cur[u][1] for u, *_ in drop)
    print(f"{len(flags)} flags; drop {len(drop)} ({tw} with a solar twin): rate without P(healthy) "
          f"{np.mean([d[1] for d in drop]):.2f}, with {np.mean([d[2] for d in drop]):.2f}; P(healthy) "
          f"{min(d[3] for d in drop):.3f}-{max(d[3] for d in drop):.3f}")
    json.dump({"_how": f"python src/pvf_healthy_lists.py --sub {a.sub} --cut {a.cut} --keep-base {a.keep_base}",
               "drop": [[u[0], u[1], round(float(h), 4)] for u, _, _, h in drop], "add": []}, open(a.out, "w"))


if __name__ == "__main__":
    main()
