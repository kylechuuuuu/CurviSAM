"""Backbone-agnostic dual-level adapters + multi-scale 3D decoder.

Any encoder that returns a list of feature maps (finest -> coarsest) can be
adapted:

    feats = backbone.encoder(x)                 # [f1/2, f1/4, f1/8, f1/16]
    feats = dual_level(feats)                   # SACM-style adaptation
    logits = decoder(feats)                     # back to input resolution

Level 1 (internal): a residual conv bottleneck adapter after every stage.
Level 2 (external): a parallel adapter per *skip*, gated by a learned scalar and
                    feeding the decoder, plus SACM's softmax-over-depth
                    aggregation of the adapter deltas injected at the coarsest
                    level.  Both are zero-initialised -> identity at step 0.
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAdapter3D(nn.Module):
    """Channel-first residual bottleneck adapter (returns the delta only)."""

    def __init__(self, ch: int, ratio: float = 0.25) -> None:
        super().__init__()
        hidden = max(8, int(round(ch * ratio)))
        self.norm = nn.GroupNorm(1, ch)
        self.down = nn.Conv3d(ch, hidden, 1, bias=False)
        self.act = nn.GELU()
        self.up = nn.Conv3d(hidden, ch, 1, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.act(self.down(self.norm(x))))


class DualLevelAdapter3D(nn.Module):
    """SACM's two-level adapter, generalised to a multi-scale encoder.

    level 1: x_i <- x_i + internal_i(x_i)
    level 2: x_i <- x_i + sigmoid(gate_i) * external_i(x_i)
             coarsest feature additionally gets the softmax-weighted sum of all
             external deltas (the original SACM fusion).
    """

    def __init__(self, channels: Sequence[int], ratio: float = 0.25,
                 sacm_fusion: bool = True, use_internal: bool = True,
                 use_external: bool = True) -> None:
        super().__init__()
        self.channels = list(channels)
        self.use_internal = use_internal
        self.use_external = use_external
        self.internal = nn.ModuleList([ConvAdapter3D(c, ratio) for c in channels])
        self.external = nn.ModuleList([ConvAdapter3D(c, ratio) for c in channels])
        self.gate = nn.Parameter(torch.zeros(len(channels)))
        self.sacm_fusion = sacm_fusion
        if sacm_fusion:
            self.level_score = nn.ModuleList([nn.Conv3d(c, 1, 1) for c in channels])
            self.project = nn.ModuleList()
            coarse = channels[-1]
            for c in channels[:-1]:
                self.project.append(nn.Conv3d(c, coarse, 1, bias=False))

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        out, deltas = [], []
        for i, (f, ch) in enumerate(zip(feats, self.channels)):
            if self.use_internal:
                f = f + self.internal[i](f)
            if self.use_external:
                d = self.external[i](f)
                deltas.append(d)
                f = f + torch.sigmoid(self.gate[i]) * d
            else:
                deltas.append(torch.zeros_like(f))
            out.append(f)

        if self.sacm_fusion and len(out) > 1:
            coarse = out[-1]
            pooled = []
            for i, f in enumerate(out):
                s = self.level_score[i](f.mean(dim=(2, 3, 4), keepdim=True)).mean()
                pooled.append(s)
            w = F.softmax(torch.stack(pooled), dim=0)
            agg = None
            for i, o in enumerate(out):
                di = self.project[i](deltas[i]) if i < len(self.project) else deltas[i]
                di = F.interpolate(di, size=coarse.shape[2:], mode="trilinear",
                                   align_corners=False)
                agg = di * w[i] if agg is None else agg + di * w[i]
            out[-1] = coarse + agg
        return out


class ConvBlock3D(nn.Module):
    def __init__(self, cin: int, cout: int, groups: int = 8) -> None:
        super().__init__()
        groups = min(groups, cout)
        while cout % groups:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(groups, cout), nn.GELU(),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(groups, cout), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class MultiScaleDecoder3D(nn.Module):
    """UNet decoder over the adapted skips (finest -> coarsest)."""

    def __init__(self, channels: Sequence[int], stem_ch: int = 32,
                 use_image_skip: bool = True, use_attr: bool = False) -> None:
        super().__init__()
        self.channels = list(channels)
        self.use_attr = bool(use_attr)
        n = len(channels)
        self.use_image_skip = use_image_skip
        # stem for the full-resolution detail (stride 1 conv chain is too costly;
        # use stride 2 then a final upsample)
        self.stem = nn.Sequential(
            nn.Conv3d(1, 16, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 16),
            nn.GELU(),
            nn.Conv3d(16, stem_ch, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, stem_ch), nn.GELU(),
        )
        proj = []
        for c in channels:
            proj.append(nn.Conv3d(c + (stem_ch if use_image_skip else 0), 64, 1))
        self.proj = nn.ModuleList(proj)
        self.blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        cin = 64
        for i in range(n - 1, 0, -1):
            cout = max(16, 64 // (2 ** (n - i)))
            self.ups.append(nn.ConvTranspose3d(cin, cout, 2, stride=2))
            self.blocks.append(ConvBlock3D(cout + 64, cout))
            cin = cout
        self.head = nn.Sequential(ConvBlock3D(cin, 16),
                                  nn.Conv3d(16, 1, 1))
        if self.use_attr:
            # geometry-aware plug-in: centerline / log-radius heads + zero-init
            # tube residual on the mask logits (same design as ConvDecoder3DAttr)
            self.attr_stem = ConvBlock3D(cin, 32)
            self.branch_center = nn.Conv3d(32, 1, 1)
            self.branch_width = nn.Conv3d(32, 1, 1)
            self.attr_res = nn.Conv3d(4, 1, 1)
            nn.init.zeros_(self.attr_res.weight)
            nn.init.zeros_(self.attr_res.bias)

    def forward(self, feats: List[torch.Tensor], image: torch.Tensor) -> torch.Tensor:
        s2 = self.stem(image)                       # 1/4 resolution
        f = []
        for p, x in zip(self.proj, feats):
            if self.use_image_skip:
                s = F.interpolate(s2, size=x.shape[2:], mode="trilinear", align_corners=False)
                f.append(p(torch.cat([x, s], dim=1)))
            else:
                f.append(p(x))
        x = f[-1]
        for j, (up, blk) in enumerate(zip(self.ups, self.blocks)):
            skip = f[len(f) - 2 - j]
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear",
                                  align_corners=False)
            x = blk(torch.cat([x, skip], dim=1))
        logits = self.head(x)
        if self.use_attr:
            from .convdec_attr import soft_distance_3d
            h = self.attr_stem(x)
            center = self.branch_center(h)
            width = self.branch_width(h)
            radius = F.softplus(width)
            dist = soft_distance_3d(center, 6)
            render = torch.sigmoid((radius - dist) / 0.5)
            logits = logits + self.attr_res(torch.cat([center, width, dist, render], 1))
        if logits.shape[2:] != image.shape[2:]:
            logits = F.interpolate(logits, size=image.shape[2:], mode="trilinear",
                                   align_corners=False)
        if self.use_attr:
            size = image.shape[2:]
            return {"masks": logits,
                    "skeleton": F.interpolate(center, size=size, mode="trilinear",
                                              align_corners=False),
                    "width": F.interpolate(width, size=size, mode="trilinear",
                                           align_corners=False)}
        return logits


class AdaptedSegmenter(nn.Module):
    """Frozen multi-scale encoder + dual-level adapters + conv decoder."""

    def __init__(self, encoder: nn.Module, channels: Sequence[int],
                 adapter_ratio: float = 0.25, stem_ch: int = 32,
                 use_image_skip: bool = True, use_internal: bool = True,
                 use_external: bool = True, use_attr: bool = False) -> None:
        super().__init__()
        self.encoder = encoder
        self.adapters = DualLevelAdapter3D(channels, adapter_ratio,
                                           use_internal=use_internal,
                                           use_external=use_external)
        self.decoder = MultiScaleDecoder3D(channels, stem_ch, use_image_skip,
                                           use_attr=use_attr)
        self.dla_enabled = True

    def set_dla(self, enabled: bool) -> None:
        self.dla_enabled = bool(enabled)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(image)
        if self.dla_enabled:
            feats = self.adapters(feats)
        return self.decoder(feats, image)


def count_trainable(module: nn.Module, adapters: bool = True, decoder: bool = True):
    for p in module.parameters():
        p.requires_grad = False
    keep = []
    for name, p in module.named_parameters():
        if adapters and name.startswith("adapters."):
            p.requires_grad = True
            keep.append(p)
        elif decoder and name.startswith("decoder."):
            p.requires_grad = True
            keep.append(p)
    total = sum(p.numel() for p in module.parameters())
    return keep, sum(p.numel() for p in keep), total
