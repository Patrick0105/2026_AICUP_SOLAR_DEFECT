"""Mean width / height ratio of an outline source against the cached quads."""
import json, sys, numpy as np
def ext(q):
    q = np.asarray(q, float); return q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()
for pair in sys.argv[1:]:
    a, b = pair.split(":")
    A, B = json.load(open(a)), json.load(open(b))
    rw, rh, dx, dy = [], [], [], []
    for k in A:
        for qa, qb in zip(A[k] or [], B.get(k) or []):
            if qa is None or qb is None:
                continue
            x0, x1, y0, y1 = ext(qa); X0, X1, Y0, Y1 = ext(qb)
            if X1 - X0 < 5 or Y1 - Y0 < 5:
                continue
            rw.append((x1 - x0) / (X1 - X0)); rh.append((y1 - y0) / (Y1 - Y0))
            dx.append((x0 + x1 - X0 - X1) / 2); dy.append((y0 + y1 - Y0 - Y1) / 2)
    rw, rh = np.array(rw), np.array(rh)
    name = a.split("/")[-1].replace("_indexed_IR_new.json", "")
    print(f"{name:34s} n {len(rw):6d}  W x{rw.mean():.4f}  H x{rh.mean():.4f}  W/H x{(rw / rh).mean():.4f}  "
          f"dCx {np.mean(dx):+.3f}  dCy {np.mean(dy):+.3f}")
