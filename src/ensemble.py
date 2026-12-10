"""Average the probability maps of several segmentation models before instance extraction."""
from __future__ import annotations

import numpy as np
import torch

from detect_seg import instances, predict_maps
from model import UNet


def load_models(ckpts, device):
    models = []
    for c in ckpts:
        ck = torch.load(c, map_location="cpu", weights_only=False)
        m = UNet(encoder=ck["args"]["encoder"], in_chans=1, out_ch=3, pretrained=False)
        m.load_state_dict(ck["model"])
        models.append(m.to(device).eval())
    return models


def mean_maps(models, gray, device, weights=None, infer_scale=1.0):
    acc = None
    w = weights or [1.0] * len(models)
    total = float(sum(w))
    for m, wi in zip(models, w):
        p = predict_maps(m, gray, device, infer_scale=infer_scale) * (wi / total)
        acc = p if acc is None else acc + p
    return acc


def detect_ensemble(models, gray, modality, device, weights=None, **kw):
    return instances(mean_maps(models, gray, device, weights), modality, **kw)


def flip_tta_maps(model, gray, device):
    outs = []
    for fh in (False, True):
        for fv in (False, True):
            g = gray[:, ::-1] if fh else gray
            g = g[::-1] if fv else g
            p = predict_maps(model, np.ascontiguousarray(g), device)
            if fv:
                p = p[:, ::-1]
            if fh:
                p = p[:, :, ::-1]
            outs.append(np.ascontiguousarray(p))
    return np.mean(outs, axis=0)
