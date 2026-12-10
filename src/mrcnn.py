"""Mask R-CNN (torchvision ResNet50-FPN v2) training and inference on modules."""
import glob, json, math, os, random, sys, time
import cv2
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

S = float(os.environ.get("MRCNN_SCALE", "2.0"))
COLOR = os.environ.get("MRCNN_COLOR", "0") == "1"
STYLE = os.environ.get("MRCNN_STYLE", "0") == "1"
MIN_SIZE, MAX_SIZE = int(os.environ.get("MRCNN_MIN", "1024")), int(os.environ.get("MRCNN_MAX", "1280"))


ARCH = os.environ.get("MRCNN_ARCH", "v2")


def build(coco=True):
    net = maskrcnn_resnet50_fpn if ARCH == "v1" else maskrcnn_resnet50_fpn_v2
    m = net(weights="COCO_V1" if coco else None, min_size=MIN_SIZE, max_size=MAX_SIZE,
                                 box_detections_per_img=300, rpn_pre_nms_top_n_test=2000, rpn_post_nms_top_n_test=1000,
                                 box_batch_size_per_image=512)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    return m


def load_frame(path):
    if COLOR:
        im = cv2.imread(path)[:, :, ::-1]
        return np.ascontiguousarray(im if S == 1.0 else cv2.resize(im, None, fx=S, fy=S, interpolation=cv2.INTER_LINEAR))
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, None, fx=S, fy=S, interpolation=cv2.INTER_LINEAR)
    return np.repeat(g[:, :, None], 3, axis=2)


def sample(img_path, lab_path, train):
    im = load_frame(img_path); H, W = im.shape[:2]
    polys = []
    for line in open(lab_path).read().split("\n") if os.path.exists(lab_path) else []:
        v = line.split()
        if len(v) >= 7:
            polys.append(np.float32(v[1:]).reshape(-1, 2) * [W, H])
    if train:
        if STYLE and polys and random.random() < 0.8:
            from yolo_style_train import style
            im = style(im, polys)
        if random.random() < 0.5:
            im = im[:, ::-1]; polys = [np.stack([W - p[:, 0], p[:, 1]], 1) for p in polys]
        if random.random() < 0.5:
            im = im[::-1]; polys = [np.stack([p[:, 0], H - p[:, 1]], 1) for p in polys]
        a, b = random.uniform(0.8, 1.2), random.uniform(-20, 20)
        im = np.clip(im.astype(np.float32) * a + b, 0, 255)
    masks, boxes = [], []
    for p in polys:
        x0, y0 = np.clip(p.min(0), 0, [W, H]); x1, y1 = np.clip(p.max(0), 0, [W, H])
        if (x1 - x0) * (y1 - y0) < 16:
            continue
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(p * 4).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=2)
        masks.append(m); boxes.append([x0, y0, x1, y1])
    x = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
    t = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "labels": torch.ones(len(boxes), dtype=torch.int64),
         "masks": torch.from_numpy(np.stack(masks)) if masks else torch.zeros((0, H, W), dtype=torch.uint8)}
    return x, t


class Frames(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return sample(*self.items[i], True)


def train(data, splits, out, minutes):
    items = []
    for sp in splits.split(","):
        for f in sorted(glob.glob(os.path.join(data, "images", sp, "*.jpg"))):
            items.append((f, os.path.join(data, "labels", sp, os.path.basename(f)[:-4] + ".txt")))
    dev = "cuda"; model = build().to(dev).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.02, momentum=0.9, weight_decay=1e-4)
    bs, t0, it = 8, time.time(), 0
    per_epoch = math.ceil(len(items) / bs)
    budget = minutes * 60
    est_total = None
    dl = torch.utils.data.DataLoader(Frames(items), batch_size=bs, shuffle=True, num_workers=6, drop_last=True,
                                     collate_fn=lambda b: tuple(zip(*b)), persistent_workers=True, prefetch_factor=2)
    while True:
        for xs, ts in dl:
            el = time.time() - t0
            if el > budget:
                torch.save(model.state_dict(), out); print(f"MRCNN train best: {it} iterations ({it / per_epoch:.1f} epochs) in {el / 60:.1f} min -> {out}", flush=True)
                os._exit(0)
            if it == 50:
                est_total = int(budget / (el / 50))
            frac = it / est_total if est_total else 0.0
            lr = 0.02 * min(1.0, (it + 1) / 200) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.95 + 0.05)
            for g in opt.param_groups:
                g["lr"] = lr
            xs = [x.to(dev, non_blocking=True) for x in xs]; ts = [{k: v.to(dev, non_blocking=True) for k, v in t.items()} for t in ts]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = sum(model(xs, ts).values())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0); opt.step(); it += 1
            if it % 100 == 0:
                print(f"iter {it} ({it / per_epoch:.1f} ep) loss {loss.item():.3f} lr {lr:.4f} {it / (time.time() - t0):.2f} it/s "
                      f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


def quad4(c):
    hull = cv2.convexHull(c); peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            return a.reshape(4, 2).astype(float).tolist()
        if len(a) < 4:
            break
    return cv2.boxPoints(cv2.minAreaRect(c)).tolist()


@torch.no_grad()
def dump(weights, pattern, out, prefix=""):
    model = build(coco=False); model.load_state_dict(torch.load(weights, map_location="cpu")); model = model.cuda().eval()
    res = {}
    for n, f in enumerate(sorted(glob.glob(pattern))):
        im = load_frame(f)
        fl = os.environ.get("MRCNN_FLIP", "")
        if fl:
            im = np.ascontiguousarray(im[::-1 if "v" in fl else 1, ::-1 if "h" in fl else 1])
        x = torch.from_numpy(im).permute(2, 0, 1).float().cuda() / 255.0
        o = model([x])[0]
        keep = o["scores"] >= 0.3
        rects, q4, conf = [], [], []
        if os.environ.get("MRCNN_BOXES"):
            for bx, sc in zip(o["boxes"][keep].cpu().numpy() / S, o["scores"][keep].cpu().numpy()):
                x0, y0, x1, y1 = [round(float(v), 2) for v in bx]
                r = [[x1, y1], [x0, y1], [x0, y0], [x1, y0]]
                rects.append(r); q4.append(r); conf.append(round(float(sc), 4))
            key = prefix + os.path.basename(f) if prefix else os.path.basename(f)[:-4]
            res[key] = {"quads": rects, "quads4": q4, "conf": conf}
            continue
        for m, sc in zip(o["masks"][keep, 0].cpu().numpy(), o["scores"][keep].cpu().numpy()):
            cnts, _ = cv2.findContours((m > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) < 80:
                continue
            rects.append((cv2.boxPoints(cv2.minAreaRect(c)) / S).round(2).tolist())
            q4.append((np.float64(quad4(c)) / S).round(2).tolist()); conf.append(round(float(sc), 4))
        key = prefix + os.path.basename(f) if prefix else os.path.basename(f)[:-4]
        if fl:
            Hs, Ws = im.shape[0] / S, im.shape[1] / S
            back = lambda q: [[round((Ws - 1 / S - x) if "h" in fl else x, 2), round((Hs - 1 / S - y) if "v" in fl else y, 2)]
                              for x, y in q]
            rects, q4 = [back(q) for q in rects], [back(q) for q in q4]
        res[key] = {"quads": rects, "quads4": q4, "conf": conf}
        if n % 100 == 0:
            print(f"{n} {f}: {len(rects)} instances", flush=True)
    json.dump(res, open(out, "w"))
    print(f"MRCNN dump best: {len(res)} frames, {sum(len(v['quads']) for v in res.values())} instances -> {out}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]))
    else:
        dump(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else "")
