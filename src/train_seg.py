"""Train the U-Net panel segmentation model for one modality and fold."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import PanelDataset, hard_split_ids, split_ids, worker_init
from detect_seg import DEFAULTS, detect, instances, predict_maps
from metric import accumulate, f1_from, to_polygon
from model import SegLoss, UNet


def selection_subset(root, modality, ids, limit, seed=0):
    if limit is None or limit >= len(ids):
        return list(ids)
    anom, plain = [], []
    for iid in ids:
        p = os.path.join(root, modality, "label", f"{iid}.json")
        shapes = json.load(open(p))["shapes"] if os.path.exists(p) else []
        (anom if any(s["label"] != "solar_panel" for s in shapes) else plain).append(iid)
    rng = np.random.RandomState(seed)
    k_anom = min(len(anom), int(round(limit * len(anom) / max(len(ids), 1))))
    pick = list(rng.choice(anom, k_anom, replace=False)) if k_anom else []
    k_plain = min(len(plain), limit - len(pick))
    pick += list(rng.choice(plain, k_plain, replace=False)) if k_plain else []
    return sorted(pick)


def val_metric(model, root, modality, ids, device, thresholds=None, limit=None, use=None):
    model.eval()
    th = dict(DEFAULTS)
    if thresholds:
        th.update(thresholds)
    gt_by, pr_by = {}, {}
    if use is None:
        use = ids if limit is None else ids[:limit]
    for iid in use:
        gray = cv2.imread(os.path.join(root, modality, "image", f"{iid}.jpg"), cv2.IMREAD_GRAYSCALE)
        ann = json.load(open(os.path.join(root, modality, "label", f"{iid}.json")))
        g = []
        for s in ann["shapes"]:
            poly = to_polygon(s["points"])
            if poly is not None:
                g.append({"label": s["label"], "poly": poly, "points": s["points"],
                          "reason": s.get("reason")})
        p = []
        for o in detect(model, gray, modality, device, adaptive=True, **th):
            poly = to_polygon(o["points"])
            if poly is not None:
                p.append({"label": o["label"], "poly": poly, "points": o["points"], "reason": None})
        gt_by[iid], pr_by[iid] = g, p
    acc = accumulate(gt_by, pr_by, scoring="tiou", matching="index")
    micro, per = f1_from(acc, "micro")
    macro, _ = f1_from(acc, "macro")
    model.train()
    return micro, macro, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="9_16_train_set/train")
    ap.add_argument("--groups", default="outputs/scene_groups.json")
    ap.add_argument("--modality", required=True, choices=["EO", "IR"])
    ap.add_argument("--fold", type=int, default=0,
                    help="-1 trains on all data (no validation) for the shipping model")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--crop", type=int, default=None, help="default 768 for EO, 512 for IR")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--val-limit", type=int, default=60,
                    help="frames used for checkpoint selection; kept fixed so scores stay comparable")
    ap.add_argument("--out", default="outputs/models")
    ap.add_argument("--tag", default=None,
                    help="checkpoint basename; defaults to modality_fold_encoder. "
                         "Two runs sharing a tag overwrite each other's weights "
                         "mid-flight, which silently invalidates any tuning or "
                         "prediction reading that file -- give concurrent runs distinct tags.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--swa-epochs", type=int, default=10,
                    help="average weights over this many final epochs (0 disables)")
    ap.add_argument("--hard-split", action="store_true",
                    help="use the site-proxy split instead of a CV fold")
    ap.add_argument("--heavy-aug", action="store_true",
                    help="strong photometric augmentation, aimed at the anomaly channel")
    ap.add_argument("--no-scale-norm", action="store_true",
                    help="train on native-resolution crops only (the old recipe)")
    args = ap.parse_args()

    crop = args.crop or (768 if args.modality == "EO" else 512)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.hard_split:
        tr_ids, va_ids = hard_split_ids(args.root, args.modality)
    else:
        tr_ids, va_ids = split_ids(args.root, args.modality, args.groups,
                                   args.fold, args.n_folds)
    groups = json.load(open(args.groups))
    print(f"{args.modality} fold {args.fold}: train {len(tr_ids)} frames "
          f"({len(set(groups[i] for i in tr_ids))} scenes) | "
          f"val {len(va_ids)} frames ({len(set(groups[i] for i in va_ids))} scenes)")

    ds = PanelDataset(args.root, args.modality, tr_ids, crop=crop, train=True,
                      scale_norm=not args.no_scale_norm, heavy_aug=args.heavy_aug)
    print(f"scale-normalised crops: {not args.no_scale_norm} | "
          f"heavy photometric aug: {args.heavy_aug}")
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    pin_memory=True, drop_last=True, persistent_workers=args.workers > 0,
                    worker_init_fn=worker_init,
                    generator=torch.Generator().manual_seed(args.seed))

    model = UNet(encoder=args.encoder, in_chans=1, out_ch=3, pretrained=True).to(args.device)
    crit = SegLoss().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, pct_start=0.25,
                                                total_steps=args.epochs * len(dl))

    if not va_ids:
        print("no validation set (training on all data) -- checkpoints saved by epoch only")
    sel_ids = selection_subset(args.root, args.modality, va_ids, args.val_limit)
    n_an = sum(1 for i in sel_ids
               if any(s["label"] != "solar_panel"
                      for s in json.load(open(os.path.join(
                          args.root, args.modality, "label", f"{i}.json")))["shapes"]))
    print(f"selection subset: {len(sel_ids)} frames, {n_an} with anomalies")

    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or f"{args.modality}_fold{args.fold}_{args.encoder}"
    best, history = -1.0, []
    swa_state, swa_n = None, 0
    swa_from = args.epochs - args.swa_epochs + 1 if args.swa_epochs > 0 else args.epochs + 1
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        run, nb = 0.0, 0
        for x, y, _ in dl:
            x = x.to(args.device, non_blocking=True)
            y = y.to(args.device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            run += float(loss)
            nb += 1

        if ep >= swa_from:
            sd = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = sd
            else:
                for k in swa_state:
                    swa_state[k] += sd[k]
            swa_n += 1

        line = f"ep {ep:3d}/{args.epochs}  loss {run / max(nb, 1):.4f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:6.0f}s"
        if va_ids and (ep % args.val_every == 0 or ep == args.epochs):
            micro, macro, per = val_metric(model, args.root, args.modality, va_ids,
                                           args.device, use=sel_ids)
            anom = per["crack" if args.modality == "EO" else "hotspot"][2]
            line += f"  | F1 micro {micro:.4f} macro {macro:.4f} panel {per['solar_panel'][2]:.4f} anom {anom:.4f}"
            history.append({"epoch": ep, "micro": micro, "macro": macro, "anomaly_f1": anom})
            if micro > best:
                best = micro
                torch.save({"model": model.state_dict(), "args": vars(args),
                            "epoch": ep, "micro": micro, "macro": macro},
                           os.path.join(args.out, f"{tag}_best.pt"))
                line += "  *best"
        print(line, flush=True)

    torch.save({"model": model.state_dict(), "args": vars(args),
                "epoch": args.epochs, "micro": None, "macro": None},
               os.path.join(args.out, f"{tag}_last.pt"))
    if swa_state is not None and swa_n > 1:
        avg = {k: (v / swa_n) for k, v in swa_state.items()}
        for k, v in model.state_dict().items():
            if not torch.is_floating_point(v):
                avg[k] = v.detach().cpu()
        torch.save({"model": avg, "args": vars(args), "epoch": args.epochs,
                    "swa_epochs": swa_n, "micro": None, "macro": None},
                   os.path.join(args.out, f"{tag}_swa.pt"))
        print(f"SWA over the last {swa_n} epochs -> {args.out}/{tag}_swa.pt")
    if va_ids:
        full_micro, full_macro, full_per = val_metric(model, args.root, args.modality,
                                                      va_ids, args.device, limit=None)
        print(f"\nlast epoch on the FULL val set ({len(va_ids)} frames): "
              f"micro {full_micro:.4f} macro {full_macro:.4f}")
    else:
        full_micro = full_macro = None
    json.dump({"tag": tag, "best_micro_on_subset": best, "val_limit": args.val_limit,
               "last_epoch_full_val": {"micro": full_micro, "macro": full_macro},
               "n_train": len(tr_ids), "n_val": len(va_ids), "history": history},
              open(os.path.join(args.out, f"{tag}_log.json"), "w"), indent=2)
    print(f"best F1_TIoU on the selection subset {best:.4f} -> {args.out}/{tag}_best.pt")
    print(f"last epoch also saved -> {args.out}/{tag}_last.pt "
          f"(tune thresholds on both before choosing)")


if __name__ == "__main__":
    main()
