"""Merge the two cross-fitted self-training halves into one test dump."""
from __future__ import annotations

import argparse
import json
import os

PASSES = ("outputs/ir/yolo_quads_test_raw_{m}_pseudo_{h}.json",
          "outputs/ir/flip/raw_IR_{m}_pseudo_{h}_h.json", "outputs/ir/flip/raw_IR_{m}_pseudo_{h}_v.json",
          "outputs/ir/flip/raw_IR_{m}_pseudo_{h}_hv.json")
SCALE = "outputs/ir/scale/raw_IR_{m}_pseudo_{h}_s{s}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--halves", default="pseudo")
    ap.add_argument("--model", default="11l", help="the tag of scripts/pseudo_ir.sh (M=)")
    ap.add_argument("--names", default="a,b", help="the two halves (scripts/pseudo_ir.sh <half>)")
    ap.add_argument("--tag", default="x", help="name of the merged dumps in place of the half")
    ap.add_argument("--scales", default="1152,1408", help="the scale passes' sizes (scripts/pseudo_rfdetr.sh: input sides)")
    ap.add_argument("--rtdetr", default="", help="TAG of scripts/pseudo_rtdetr.sh: merge its dumps "
                    "(outputs/ir/rtdetr/pseudo<TAG>_<half>...) instead of the YOLO ones; the merged half is named by --tag")
    a = ap.parse_args()
    ha, hb = a.names.split(",")
    half = {}
    for h, lab in ((ha, "a"), (hb, "b")):
        for s in open(os.path.join(a.halves, f"{h}.txt")).read().split():
            half[s] = lab
    if a.rtdetr:
        passes = tuple(f"outputs/ir/rtdetr/pseudo{a.rtdetr}_{{h}}{f}.json" for f in ("", "_h", "_v", "_hv")) + \
            tuple(f"outputs/ir/rtdetr/pseudo{a.rtdetr}_{{h}}_s{v}.json" for v in a.scales.split(",") if v)
    else:
        passes = PASSES + tuple(SCALE.replace("{s}", v) for v in a.scales.split(","))
    for p in passes:
        p = p.replace("{m}", a.model)
        A, B = json.load(open(p.format(h=ha))), json.load(open(p.format(h=hb)))
        out, n = {}, {"a": 0, "b": 0, "other": 0}
        for k in sorted(set(A) | set(B)):
            h = half.get(os.path.basename(k).rsplit(".", 1)[0])
            if h == "a":
                out[k] = B[k]; n["a"] += 1
            elif h == "b":
                out[k] = A[k]; n["b"] += 1
            else:
                out[k] = A.get(k, B.get(k)); n["other"] += 1
        dst = p.format(h=a.tag)
        json.dump(out, open(dst, "w"))
        print(f"{dst}: half a from model b {n['a']}, half b from model a {n['b']}, other frames {n['other']}")


if __name__ == "__main__":
    main()
