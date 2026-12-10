"""SAM 2.1 outlines for every cached test quad."""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2

from sam_refine_check import sam_outlines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/final_cache.json")
    ap.add_argument("--test-root", default="test_set")
    ap.add_argument("--weights", default="sam2.1_l.pt")
    ap.add_argument("--mods", default="EO,IR")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-lines", default=None)
    args = ap.parse_args()
    from ultralytics import SAM
    model = SAM(args.weights)
    cache = json.load(open(args.cache))
    mods = args.mods.split(",")
    out, out_l, n_ok, n_q = {}, {}, 0, 0
    keys = [k for k in sorted(cache) if ("EO" if "/EO/" in k else "IR") in mods]
    for n, k in enumerate(keys):
        mod = "EO" if "/EO/" in k else "IR"
        quads = cache[k]["quads"]
        img = cv2.imread(os.path.join(args.test_root, k))
        if mod == "IR":
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        r, l = sam_outlines(model, img, quads, device=args.device) if quads else ([], [])
        out[k] = [None if a is None else [[round(x, 2), round(y, 2)] for x, y in a] for a in r]
        out_l[k] = [None if a is None else [[round(x, 2), round(y, 2)] for x, y in a] for a in l]
        n_ok += sum(a is not None for a in r); n_q += len(quads)
        if n % 100 == 0:
            print(f"{n}/{len(keys)} {k}: {sum(a is not None for a in r)} of {len(quads)} redrawn", flush=True)
    json.dump(out, open(args.out, "w"))
    if args.out_lines:
        json.dump(out_l, open(args.out_lines, "w"))
    print(f"SAM test quads best: {n_ok} of {n_q} test quads redrawn ({','.join(mods)}) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
