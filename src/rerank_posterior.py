"""Calibrated hotspot posteriors from the module reranker: marks to drop and modules to add."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy.stats import norm
from shapely.geometry import Polygon


def marks_of(sub, mods, keys):
    out = set()
    for k in keys:
        mp = [Polygon(m["points"]) for m in mods[k]]
        for o in sub.get(k, []):
            if o["label"] == "hotspot":
                p = Polygon(o["points"]); io = [p.intersection(m).area / p.union(m).area for m in mp]
                if max(io) > 0.5:
                    out.add((k, int(np.argmax(io))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True, help="comma-separated members; '|' splits them into families of equal weight")
    ap.add_argument("--scores", default="outputs/ir/hot_rerank/scores_{}_h-1.json")
    ap.add_argument("--fit-submission", required=True, help="the submission whose marks the measured groups were read on")
    ap.add_argument("--modules", default="outputs/ir/hot_cls_test.json")
    ap.add_argument("--exclude", nargs="*", default=[], help="drop lists already applied (their marks are neither dropped nor added)")
    ap.add_argument("--precision", type=float, default=0.63)
    ap.add_argument("--keep-rate", type=float, default=0.65)
    ap.add_argument("--drop-below", type=float, default=0.0)
    ap.add_argument("--add", type=int, default=0)
    ap.add_argument("--add-min-rate", type=float, default=0.13)
    ap.add_argument("--group-offset", type=int, default=0, help="1: take each fit group's shrunk residual off its members' scores")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from hot_ctx_probe import measured_groups
    fams = [f.split(",") for f in a.tags.split("|")]
    tags = [t for f in fams for t in f]
    S = {t: {(k, int(i)): x for k, i, x in json.load(open(a.scores.format(t)))["test"]} for t in tags}
    allm = sorted(S[tags[0]])
    mods = json.load(open(a.modules))["frames"]
    marks = marks_of(json.load(open(a.fit_submission)), mods, sorted({k for k, _ in allm}))
    M = sorted(marks); U = [m for m in allm if m not in marks]

    def ens(ms):
        fm = []
        for f in fams:
            pr = []
            for t in f:
                ref = np.sort([S[t][m] for m in M])
                pr.append(np.searchsorted(ref, [S[t][m] for m in ms], side="right") / len(ref))
            fm.append(np.mean(pr, 0))
        return norm.ppf(np.clip(np.mean(fm, 0), 1e-3, 1 - 1e-3))

    xM, xU = ens(M), ens(U)
    G = measured_groups(); rate = {}
    for name, mem, r in G:
        for m in mem:
            rate.setdefault(tuple(m), []).append(r)
    Mi = {m: j for j, m in enumerate(M)}
    grp = [(name, [Mi[tuple(m)] for m in mem if tuple(m) in Mi], r) for name, mem, r in G]
    grp = [g for g in grp if len(g[1]) >= 10]
    r_ = np.array([g[2] for g in grp]); mu = np.array([xM[g[1]].mean() for g in grp]); n_ = np.array([len(g[1]) for g in grp], float)
    A = np.vstack([np.ones_like(r_), r_]).T * np.sqrt(n_)[:, None]
    a0, b0 = np.linalg.lstsq(A, mu * np.sqrt(n_), rcond=None)[0]
    s = np.sqrt(sum(((xM[g[1]] - xM[g[1]].mean()) ** 2).sum() for g in grp) / (n_.sum() - len(grp)))
    d = b0 / s
    llr = lambda x: d * (x - (a0 + (a0 + b0)) / 2) / s
    dM, dU = np.zeros(len(M)), np.zeros(len(U)); shr = {}
    if a.group_offset:
        res = {name: xM[idx].mean() - (a0 + b0 * r) for name, idx, r in grp}
        se2 = {name: s ** 2 / len(idx) + b0 ** 2 * r * (1 - r) / (0.48 * len(idx)) for name, idx, r in grp}
        tau2 = max(0.0, float(np.mean([v ** 2 for v in res.values()]) - np.mean(list(se2.values()))))
        shr = {k: res[k] * tau2 / (tau2 + se2[k]) for k in res}
        names = {}
        for name, mem, r in G:
            for m in mem:
                names.setdefault(tuple(m), []).append(name)
        off = lambda m: float(np.mean([shr[n] for n in names.get(m, []) if n in shr] or [0.0]))
        dM, dU = np.array([off(m) for m in M]), np.array([off(m) for m in U])
        print(f"group offsets (between-group SD {np.sqrt(tau2):.3f}): "
              + ", ".join(f"{k} {v:+.2f}" for k, v in sorted(shr.items(), key=lambda t: t[1])))
    meas = np.array([m in rate for m in M]); P0 = np.array([np.mean(rate[m]) if m in rate else np.nan for m in M])
    base = (a.precision * len(M) - np.nansum(P0)) / (~meas).sum(); P0 = np.where(meas, P0, base)
    post = 1 / (1 + np.exp(-(np.log(P0 / (1 - P0)) + llr(xM - dM))))
    excl = set()
    for p in a.exclude:
        excl |= {(k, int(i)) for k, i, *_ in json.load(open(p))["drop"]}
    keep = set()
    for name, mem, r in G:
        if r >= a.keep_rate:
            keep |= {tuple(x) for x in mem}
    print(f"{len(M)} marks of {a.fit_submission}, {len(U)} unmarked; fit over {len(grp)} groups: d' {d:.2f} "
          f"(slope {b0:+.3f}, within-group SD {s:.3f}); marks of no measured group at prior {base:.3f}")
    drop = sorted(([M[j][0], M[j][1], round(float(post[j]), 4)] for j in range(len(M))
                   if post[j] < a.drop_below and M[j] not in excl and M[j] not in keep), key=lambda t: t[2])
    add = []
    if a.add:
        uc = []
        for j, m in enumerate(U):
            if m in rate and min(rate[m]) > a.add_min_rate and m not in excl:
                p0 = float(np.clip(np.mean(rate[m]), 0.01, 0.99))
                uc.append((float(1 / (1 + np.exp(-(np.log(p0 / (1 - p0)) + llr(xU[j] - dU[j]))))), m, p0))
        uc.sort(key=lambda t: -t[0])
        add = [[m[0], m[1], round(p, 4)] for p, m, _ in uc[:a.add]]
        q = np.mean([p for p, _, _ in uc[:a.add]])
        print(f"add: {len(add)} of {len(uc)} unmarked modules of measured groups (> {a.add_min_rate}) in "
              f"{len({x[0] for x in add})} frames; mean posterior {q:.3f}, mean prior {np.mean([p0 for _, _, p0 in uc[:a.add]]):.3f}")
    if drop:
        print(f"drop: {len(drop)} marks with posterior < {a.drop_below} in {len({x[0] for x in drop})} frames; "
              f"mean posterior {np.mean([x[2] for x in drop]):.3f}")
    how = (f"src/rerank_posterior.py: members {tags if len(fams) == 1 else fams} on the marks' scale of {a.fit_submission}, first-moment calibration over "
           f"{len(grp)} measured groups (d' {d:.2f}); drop: posterior < {a.drop_below} (excluded {a.exclude}, groups >= "
           f"{a.keep_rate} kept); add: the {a.add} highest posteriors among unmarked modules of measured groups > {a.add_min_rate}")
    if a.group_offset:
        how += "; group offsets (shrunk residuals from the line) taken off the scores: " + ", ".join(
            f"{k} {v:+.3f}" for k, v in sorted(shr.items()))
    json.dump({"_how": how, "drop": drop, "add": add, "add_twin": [x[:2] for x in add]}, open(a.out, "w"))
    print("->", a.out)


if __name__ == "__main__":
    main()
