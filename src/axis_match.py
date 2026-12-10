"""Per-axis width/height/centre matching between two outline sets (quad_shift terms)."""
import json, sys, numpy as np
from shapely.geometry import Polygon
A, B = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])); cls = sys.argv[3]; mod = sys.argv[4] if len(sys.argv) > 4 else "IR"
WA, WB, HA, HB, DX, DY = [], [], [], [], [], []
for key in A:
    if f"/{mod}/" not in key or key not in B:
        continue
    qa = [np.array(o["points"], float) for o in A[key] if o["label"] == cls]
    qb = [np.array(o["points"], float) for o in B[key] if o["label"] == cls]
    pb = [Polygon(q) for q in qb]
    for q in qa:
        p = Polygon(q)
        if not pb:
            break
        ious = [p.intersection(x).area / max(p.union(x).area, 1e-9) for x in pb]
        j = int(np.argmax(ious))
        if ious[j] < 0.5 or ious[j] > 0.999999:
            continue
        b = qb[j]
        WA.append(np.ptp(q[:, 0])); WB.append(np.ptp(b[:, 0])); HA.append(np.ptp(q[:, 1])); HB.append(np.ptp(b[:, 1]))
        DX.append((q[:, 0].min() + q[:, 0].max() - b[:, 0].min() - b[:, 0].max()) / 2)
        DY.append((q[:, 1].min() + q[:, 1].max() - b[:, 1].min() - b[:, 1].max()) / 2)
fw, fh = np.sum(WB) / np.sum(WA), np.sum(HB) / np.sum(HA)
print(f"{cls}: {len(WA)} changed boxes; width x{fw:.6f}, height x{fh:.6f}; centre A-B dx {np.mean(DX):+.4f} dy {np.mean(DY):+.4f}")
