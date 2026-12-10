"""U-Net with a timm encoder predicting foreground, interior and anomaly maps."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, encoder="resnet34", in_chans=1, out_ch=3, pretrained=True,
                 decoder_ch=(256, 128, 64, 32)):
        super().__init__()
        self.encoder = timm.create_model(encoder, features_only=True,
                                         in_chans=in_chans, pretrained=pretrained)
        enc_ch = self.encoder.feature_info.channels()
        self.reductions = self.encoder.feature_info.reduction()

        dec, prev = [], enc_ch[-1]
        for i, ch in enumerate(decoder_ch):
            skip = enc_ch[-2 - i] if (len(enc_ch) - 2 - i) >= 0 else 0
            dec.append(ConvBlock(prev + skip, ch))
            prev = ch
        self.decoder = nn.ModuleList(dec)
        self.head = nn.Conv2d(prev, out_ch, 1)

    def forward(self, x):
        size = x.shape[-2:]
        feats = self.encoder(x)
        y = feats[-1]
        for i, block in enumerate(self.decoder):
            y = F.interpolate(y, scale_factor=2, mode="nearest")
            j = len(feats) - 2 - i
            if j >= 0:
                skip = feats[j]
                if y.shape[-2:] != skip.shape[-2:]:
                    y = F.interpolate(y, size=skip.shape[-2:], mode="nearest")
                y = torch.cat([y, skip], 1)
            y = block(y)
        y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
        return self.head(y)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    dims = (0, 2, 3)
    inter = (p * target).sum(dims)
    denom = p.sum(dims) + target.sum(dims)
    return (1 - (2 * inter + eps) / (denom + eps)).mean()


class SegLoss(nn.Module):

    def __init__(self, ch_weights=(1.0, 1.0, 3.0), bce_w=0.5):
        super().__init__()
        self.register_buffer("w", torch.tensor(ch_weights).view(1, -1, 1, 1))
        self.bce_w = bce_w

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        bce = (bce * self.w).mean()
        dice = sum(dice_loss(logits[:, i:i + 1], target[:, i:i + 1]) * self.w[0, i, 0, 0]
                   for i in range(logits.shape[1])) / self.w.sum()
        return self.bce_w * bce + (1 - self.bce_w) * dice
