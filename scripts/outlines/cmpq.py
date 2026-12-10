"""Compare two outline recipe files (matched quads, mean IoU and size ratio)."""
import json, sys
import numpy as np
from shapely.geometry import Polygon
a, b = sys.argv[1], sys.argv[2]
base = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
A, B = json.load(open(a)), json.load(open(b))
ious, ar, n_diff = [], [], 0
for k in A:
    for qa, qb in zip(A[k] or [], B.get(k) or []):
        if qa is None or qb is None:
            continue
        pa, pb = Polygon(qa), Polygon(qb)
        if pa.is_valid and pb.is_valid and pb.area > 0:
            i = pa.intersection(pb).area / pa.union(pb).area
            ious.append(i); ar.append(pa.area / pb.area); n_diff += i < 0.99999
r = float(np.mean(ar))
print(f"{len(ious)} quads, {n_diff} differ; IoU median {np.median(ious):.4f} p10 {np.percentile(ious, 10):.4f}; "
      f"area x{r:.4f} -> rescale {base / np.sqrt(r):.4f}")
