"""Train / run D-FINE (and other Hugging Face DETR models) on IR module boxes with new-site styling."""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch

BASE = "ustc-community/dfine-xlarge-obj2coco"


def canvas_size(imgsz, w=640, h=512):
    return int(round(imgsz * h / w / 32)) * 32, imgsz


def read_boxes(path, W, H):
    out = []
    if os.path.exists(path):
        for line in open(path):
            v = line.split()
            if len(v) < 5:
                continue
            p = np.asarray(v[1:], float)
            if len(p) == 4:
                cx, cy, w, h = p
                out.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
            else:
                xs, ys = p[0::2] * W, p[1::2] * H
                out.append([xs.min(), ys.min(), xs.max(), ys.max()])
    return np.asarray(out, np.float32).reshape(-1, 4)


class Frames(torch.utils.data.Dataset):

    def __init__(self, data, split, canvas, train, p_style=0.8, colour=False, lut=None):
        self.files = sorted(f for f in glob.glob(os.path.join(data, "images", split, "*")) if f.lower().endswith((".jpg", ".png")))
        self.data, self.split, self.canvas, self.train, self.p, self.colour = data, split, canvas, train, p_style, colour
        self.lut = np.load(lut) if lut else None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        img = cv2.imread(f) if self.colour else cv2.cvtColor(cv2.imread(f, cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
        H, W = img.shape[:2]
        b = read_boxes(os.path.join(self.data, "labels", self.split, os.path.splitext(os.path.basename(f))[0] + ".txt"), W, H)
        CH, CW = self.canvas
        s, ox, oy = CW / W, 0, 0
        if self.train:
            if len(b) and np.random.random() < self.p:
                from yolo_style_train import style
                img = style(img, np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], 1))
            img = np.clip(img.astype(np.float32) * np.random.uniform(0.8, 1.2) + np.random.uniform(-12, 12), 0, 255).astype(np.uint8)
            if np.random.random() < 0.5:
                img = img[:, ::-1]; b = b.copy(); b[:, [0, 2]] = W - b[:, [2, 0]]
            if np.random.random() < 0.5:
                img = img[::-1]; b = b.copy(); b[:, [1, 3]] = H - b[:, [3, 1]]
            s *= np.random.uniform(0.75, 1.25)
        if self.lut is not None:
            img = self.lut[np.ascontiguousarray(img)[:, :, 0]]
        nw, nh = int(round(W * s)), int(round(H * s))
        img = cv2.resize(np.ascontiguousarray(img), (nw, nh), interpolation=cv2.INTER_LINEAR)
        b = b * np.float32([nw / W, nh / H, nw / W, nh / H])
        if self.train:
            ox = np.random.randint(min(0, CW - nw), max(0, CW - nw) + 1)
            oy = np.random.randint(min(0, CH - nh), max(0, CH - nh) + 1)
        can = np.zeros((CH, CW, 3), np.uint8)
        x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + nw, CW), min(oy + nh, CH)
        can[y0:y1, x0:x1] = img[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        b = b + np.float32([ox, oy, ox, oy])
        a0 = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        c = b.copy(); c[:, [0, 2]] = c[:, [0, 2]].clip(0, CW); c[:, [1, 3]] = c[:, [1, 3]].clip(0, CH)
        w, h = c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]
        c = c[(w > 2) & (h > 2) & (w * h > 0.4 * a0)]
        x = torch.from_numpy(np.ascontiguousarray(can[:, :, ::-1])).permute(2, 0, 1).float().div_(255)
        box = np.stack([(c[:, 0] + c[:, 2]) / 2 / CW, (c[:, 1] + c[:, 3]) / 2 / CH, (c[:, 2] - c[:, 0]) / CW,
                        (c[:, 3] - c[:, 1]) / CH], 1).astype(np.float32).reshape(-1, 4)
        return x, {"class_labels": torch.zeros(len(box), dtype=torch.long), "boxes": torch.from_numpy(box)}


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def seed_worker(i):
    np.random.seed((torch.initial_seed() + i) % 2 ** 32)


class EMA:

    def __init__(self, model, decay, warm=1000):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay, self.warm, self.n = decay, warm, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = self.decay * (1 - math.exp(-self.n / self.warm))
        src = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src[k].detach(), alpha=1 - d)
            else:
                v.copy_(src[k])


def input_norm(path):
    f = os.path.join(path, "preprocessor_config.json")
    if not os.path.isfile(f):
        return None
    c = json.load(open(f))
    if not c.get("do_normalize"):
        return None
    return torch.tensor(c["image_mean"]).view(1, 3, 1, 1), torch.tensor(c["image_std"]).view(1, 3, 1, 1)


def normed(model, x):
    n = getattr(model, "aicup_norm", None)
    return x if n is None else (x - n[0].to(x.device)) / n[1].to(x.device)


def load_model(path, start=False):
    from transformers import AutoModelForObjectDetection
    if not start:
        m = AutoModelForObjectDetection.from_pretrained(path)
    else:
        m = AutoModelForObjectDetection.from_pretrained(path, num_labels=1, id2label={0: "module"}, label2id={"module": 0},
                                                        ignore_mismatched_sizes=True)
    m.aicup_norm = input_norm(path)
    return m


@torch.no_grad()
def predict(model, x, conf):
    out = model(pixel_values=normed(model, x))
    sc = out.logits.sigmoid().max(-1).values
    cx, cy, w, h = out.pred_boxes.unbind(-1)
    bx = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
    return [(bx[i][sc[i] >= conf].cpu().numpy(), sc[i][sc[i] >= conf].cpu().numpy()) for i in range(len(x))]


def iou_matrix(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def validate(model, ds, batch, conf=0.3):
    model.eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2, collate_fn=collate)
    tp = npred = ngt = 0; ious = []
    CH, CW = ds.canvas
    for x, labels in dl:
        for (bx, sc), lab in zip(predict(model, x.cuda(), conf), labels):
            g = lab["boxes"].numpy()
            g = np.stack([g[:, 0] - g[:, 2] / 2, g[:, 1] - g[:, 3] / 2, g[:, 0] + g[:, 2] / 2, g[:, 1] + g[:, 3] / 2], 1)
            npred += len(bx); ngt += len(g)
            if len(bx) and len(g):
                m = iou_matrix(bx * [CW, CH, CW, CH], g * [CW, CH, CW, CH])
                while m.size and m.max() >= 0.5:
                    i, j = np.unravel_index(m.argmax(), m.shape)
                    ious.append(m[i, j]); tp += 1; m[i, :] = 0; m[:, j] = 0
    return tp / max(npred, 1), tp / max(ngt, 1), float(np.mean(ious)) if ious else 0.0


def train(args):
    if os.environ.get("DFINE_MEM_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["DFINE_MEM_FRACTION"]))
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    canvas = (args.imgsz, args.imgsz) if args.square else canvas_size(args.imgsz)
    ds = Frames(args.data, "train", canvas, True, args.p, args.colour, args.lut)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate,
                                     drop_last=True, worker_init_fn=seed_worker, persistent_workers=args.workers > 0, pin_memory=True)
    model = load_model(args.model, start=True).cuda()
    groups = {"backbone": [], "decay": [], "no_decay": []}
    for n, p in model.named_parameters():
        if p.requires_grad:
            groups["backbone" if ".backbone." in f".{n}" else "no_decay" if p.ndim == 1 else "decay"].append(p)
    opt = torch.optim.AdamW([{"params": groups["backbone"], "lr": args.lr_backbone},
                             {"params": groups["decay"], "lr": args.lr},
                             {"params": groups["no_decay"], "lr": args.lr, "weight_decay": 0.0}], lr=args.lr, weight_decay=args.wd)
    total = args.epochs * len(dl); warm = min(500, max(1, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))))
    ema = EMA(model, args.ema)
    last, start = os.path.join(args.out, "last.pt"), 0
    if os.path.exists(last):
        ck = torch.load(last, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"]); ema.m.load_state_dict(ck["ema"]); ema.n = ck["ema_n"]
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); start = ck["epoch"]
        np.random.seed(args.seed + start); torch.manual_seed(args.seed + start)
        print(f"resumed from {last} at epoch {start}", flush=True)
    print(f"{args.model}: {len(ds)} frames, canvas {canvas}, batch {args.batch}, {len(dl)} steps/epoch, epochs {args.epochs}",
          flush=True)
    for ep in range(start, args.epochs):
        model.train(); t0 = time.time(); run = {}
        for it, (x, labels) in enumerate(dl):
            x = x.cuda(non_blocking=True)
            labels = [{k: v.cuda(non_blocking=True) for k, v in l.items()} for l in labels]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixel_values=normed(model, x), labels=labels)
            loss = out.loss
            if not torch.isfinite(loss):
                print(f"epoch {ep + 1} step {it}: loss {loss.item()}, skipped", flush=True)
                opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step(); sched.step(); ema.update(model)
            run["loss"] = run.get("loss", 0.0) + loss.item()
            for k, v in (getattr(out, "loss_dict", None) or {}).items():
                if k in ("loss_vfl", "loss_mal", "loss_bbox", "loss_giou", "loss_fgl", "loss_ddf"):
                    run[k] = run.get(k, 0.0) + float(v.detach() if torch.is_tensor(v) else v)
            if it % 100 == 0:
                print(f"  {ep + 1}/{args.epochs} {it}/{len(dl)} loss {loss.item():.4f} lr {sched.get_last_lr()[1]:.2e} "
                      f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G {time.time() - t0:.0f}s", flush=True)
            if args.max_steps and it + 1 >= args.max_steps:
                break
        n = it + 1
        msg = " ".join(f"{k} {v / n:.4f}" for k, v in run.items())
        ck = {"model": model.state_dict(), "ema": ema.m.state_dict(), "ema_n": ema.n, "opt": opt.state_dict(),
              "sched": sched.state_dict(), "epoch": ep + 1, "args": vars(args)}
        torch.save(ck, last + ".tmp"); os.replace(last + ".tmp", last)
        line = f"epoch {ep + 1}/{args.epochs} {time.time() - t0:.0f}s {msg}"
        if args.val_every and ((ep + 1) % args.val_every == 0 or ep + 1 == args.epochs):
            vds = Frames(args.data, "val", canvas, False, colour=args.colour, lut=args.lut)
            if len(vds):
                p, r, mi = validate(ema.m, vds, args.batch)
                line += f" | val (EMA) P {p:.4f} R {r:.4f} mIoU {mi:.4f}"
        print(line, flush=True)
        with open(os.path.join(args.out, "results.txt"), "a") as f:
            f.write(line + "\n")
    ema.m.save_pretrained(os.path.join(args.out, "final"))
    pre = os.path.join(args.model, "preprocessor_config.json")
    if os.path.isfile(pre):
        shutil.copy(pre, os.path.join(args.out, "final"))
    print(f"done: {os.path.join(args.out, 'final')}", flush=True)


def eo_tiles(model, img, canvas, conf):
    from yolo_obb_infer import EDGE, TILE, XS, Y0, nms
    h, w = img.shape[:2]; CH, CW = canvas; cands = []
    for x0 in XS:
        y0 = min(Y0, max(h - TILE, 0)); x0 = min(x0, max(w - TILE, 0))
        crop = img[y0:y0 + TILE, x0:x0 + TILE]; ch, cw = crop.shape[:2]
        x = crop if (cw, ch) == (CW, CH) else cv2.resize(crop, (CW, CH), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(np.ascontiguousarray(x[:, :, ::-1])).permute(2, 0, 1).float().div_(255)[None].cuda()
        (bx, sc), = predict(model, x, conf)
        for (x1, y1, x2, y2), c in zip(bx.astype(np.float64) * [cw, ch, cw, ch], sc):
            inner = ((x0 > 0 and x1 < EDGE) or (x0 + cw < w and x2 > cw - EDGE) or
                     (y0 > 0 and y1 < EDGE) or (y0 + ch < h and y2 > ch - EDGE))
            if not inner:
                X1, Y1, X2, Y2 = x1 + x0, y1 + y0, x2 + x0, y2 + y0
                cands.append(([[X2, Y2], [X1, Y2], [X1, Y1], [X2, Y1]], float(c)))
    kept = nms(cands)
    return [[q[2][0], q[2][1], q[0][0], q[0][1]] for q, c in kept], [c for q, c in kept]


def infer(args):
    from yolo_eval import frame_image
    model = load_model(args.weights).cuda().eval().float()
    items = [(k, os.path.join(args.test_root, k)) for k in sorted(json.load(open(args.cache))) if f"/{args.mod}/" in k]
    canvas = (args.imgsz, args.imgsz) if args.square else canvas_size(args.imgsz)
    CH, CW = canvas
    out = {}
    for n, (key, path) in enumerate(items):
        img = frame_image(path, args.mod) if not args.colour else cv2.imread(path)
        H, W = img.shape[:2]
        if args.flip:
            img = img[::-1 if "v" in args.flip else 1, ::-1 if "h" in args.flip else 1]
        if args.mod == "EO":
            bxs, sc = eo_tiles(model, np.ascontiguousarray(img), canvas, args.conf)
        else:
            x = cv2.resize(np.ascontiguousarray(img), (CW, CH), interpolation=cv2.INTER_LINEAR)
            x = torch.from_numpy(np.ascontiguousarray(x[:, :, ::-1])).permute(2, 0, 1).float().div_(255)[None].cuda()
            (bx, sc), = predict(model, x, args.conf)
            bxs = bx.astype(np.float64) * [W, H, W, H]
        quads, conf = [], []
        for (x1, y1, x2, y2), c in zip(bxs, sc):
            if "h" in args.flip:
                x1, x2 = W - x2, W - x1
            if "v" in args.flip:
                y1, y2 = H - y2, H - y1
            quads.append([[round(x2, 2), round(y2, 2)], [round(x1, 2), round(y2, 2)], [round(x1, 2), round(y1, 2)],
                          [round(x2, 2), round(y1, 2)]])
            conf.append(round(float(c), 4))
        out[key] = {"quads": quads, "conf": conf}
        if n % 100 == 0:
            print(f"{n}/{len(items)} {key}: {len(quads)} boxes", flush=True)
    json.dump(out, open(args.out, "w"))
    print(f"{args.weights} {args.mod} test: {len(out)} frames, {sum(len(v['quads']) for v in out.values())} boxes -> {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="outputs/yolo/IR_full")
    t.add_argument("--out", required=True)
    t.add_argument("--model", default=BASE)
    t.add_argument("--imgsz", type=int, default=1280)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--lr-backbone", type=float, default=2e-5)
    t.add_argument("--wd", type=float, default=1.25e-4)
    t.add_argument("--clip", type=float, default=0.1)
    t.add_argument("--ema", type=float, default=0.9995)
    t.add_argument("--p", type=float, default=0.8, help="share of training frames styled (0: plain)")
    t.add_argument("--colour", action="store_true", help="read frames in colour (pseudo-label sets); default grey")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--square", action="store_true", help="square canvas imgsz x imgsz (EO 1024 tiles); default the IR frame aspect")
    t.add_argument("--lut", default="", help="grey -> BGR table (src/new_ir_palette.py): train on frames coloured as the new site's; infer with --colour")
    t.add_argument("--val-every", type=int, default=10)
    t.add_argument("--max-steps", type=int, default=0, help="smoke test: steps per epoch")
    i = sub.add_parser("infer")
    i.add_argument("--weights", required=True)
    i.add_argument("--mod", default="IR")
    i.add_argument("--cache", default="outputs/ir/flat/cache_new_ir.json")
    i.add_argument("--test-root", default="outputs/ir/style/new_ir")
    i.add_argument("--imgsz", type=int, default=1280)
    i.add_argument("--conf", type=float, default=0.3)
    i.add_argument("--flip", default="", choices=("", "h", "v", "hv"))
    i.add_argument("--colour", action="store_true")
    i.add_argument("--square", action="store_true", help="square canvas (a model trained with --square)")
    i.add_argument("--out", required=True)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else infer(args)


if __name__ == "__main__":
    main()
