"""Compare two submission files box by box and score one against the other with the competition metric.

    python src/compare_submission.py <submission.json> <reference.json>

Prints, per class, how many boxes are identical, how many changed (with their IoU), how many exist
in only one file, and the localisation F1 (TIoU) of the first file when the second is taken as the
ground truth; for the root-cause text, how many matched anomaly boxes carry a different sentence.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from data import load_predictions
from metric import CLASSES, accumulate, f1_from


def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    a, b = load_predictions(a_path), load_predictions(b_path)
    raw_a = json.load(open(a_path, encoding="utf-8"))
    raw_b = json.load(open(b_path, encoding="utf-8"))
    print(f"{a_path} vs {b_path}: {len(a)} / {len(b)} images")
    for c in CLASSES:
        same = only_a = only_b = 0
        for k in set(raw_a) | set(raw_b):
            pa = [json.dumps(o["points"]) for o in raw_a.get(k, []) if o.get("label") == c]
            pb = [json.dumps(o["points"]) for o in raw_b.get(k, []) if o.get("label") == c]
            rest = list(pb)
            for p in pa:
                if p in rest:
                    rest.remove(p)
                    same += 1
                else:
                    only_a += 1
            only_b += len(rest)
        print(f"  {c:12s} identical boxes {same:6d} | not identical: {only_a} in the first, {only_b} in the second")
    acc = accumulate(b, a)
    _, per = f1_from(acc)
    for c in CLASSES:
        p, r, f = per[c]
        ious = np.array([x[3] for x in acc[c]["pairs"]]) if acc[c]["pairs"] else np.array([1.0])
        diff_text = sum((g.get("reason") or "") != (q.get("reason") or "") for _, g, q, _ in acc[c]["pairs"])
        print(f"  {c:12s} F1 (TIoU) against the second file {f:.6f} (P {p:.6f} R {r:.6f}); matched pairs "
              f"{len(acc[c]['pairs'])}, IoU min {ious.min():.4f}, different reason text {diff_text}")


if __name__ == "__main__":
    main()
