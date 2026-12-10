"""All-pairs ORB matching with RANSAC homographies between new-site IR frames."""
import json, os, sys, time, itertools
import cv2, numpy as np
site = json.load(open('outputs/ir/sites.json'))
cache = json.load(open('outputs/final_cache.json'))
keys = sorted(k for k in cache if '/IR/' in k and site[os.path.basename(k)] == 'new')
orb = cv2.ORB_create(2000)
feats = []
for k in keys:
    g = cv2.imread(os.path.join('9_30_test_set', k), cv2.IMREAD_GRAYSCALE)
    kp, d = orb.detectAndCompute(g, None)
    feats.append((np.float32([p.pt for p in kp]), d, g.shape))
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
t = time.time(); res = []
for a, b in itertools.combinations(range(len(keys)), 2):
    pa, da, sa = feats[a]; pb, db, sb = feats[b]
    if da is None or db is None or len(da) < 10 or len(db) < 10:
        continue
    m = [x[0] for x in bf.knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(m) < 12:
        res.append((a, b, len(m), 0)); continue
    H, inl = cv2.findHomography(pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]], cv2.RANSAC, 3.0)
    res.append((a, b, len(m), int(inl.sum()) if inl is not None else 0))
print(f"{len(res)} pairs in {time.time() - t:.0f}s")
inl = np.array([r[3] for r in res])
for th in (15, 25, 40, 60, 100):
    sel = inl >= th
    frames = {r[0] for r, s in zip(res, sel) if s} | {r[1] for r, s in zip(res, sel) if s}
    print(f"pairs with >= {th} inliers: {int(sel.sum())}, frames involved: {len(frames)}")
top = sorted(res, key=lambda r: -r[3])[:12]
for a, b, nm, ni in top:
    print(os.path.basename(keys[a]), os.path.basename(keys[b]), nm, ni)
json.dump({"keys": keys, "pairs": res}, open(sys.argv[1], 'w'))
