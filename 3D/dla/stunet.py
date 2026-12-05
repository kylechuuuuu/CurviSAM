"""STU-Net (nnU-Net v1 architecture) as a frozen multi-scale encoder.

STU-Net checkpoints keep the nnU-Net-v1 naming (`conv_blocks_context.{s}.0.conv{1,2,3}`),
so the encoder is re-implemented here with exactly those module names; only the
`conv_blocks_context.*` tensors are loaded (the original decoder / seg_outputs are
replaced by our own multi-scale decoder).

Architecture of the released checkpoints: 6 stages, features
[32, 64, 128, 256, 512, 512], one residual block per stage, first stage stride 1,
then stride 2 -> skips at 1/1, 1/2, 1/4, 1/8, 1/16, 1/32.
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock3D(nn.Module):
    """nnU-Net v1 ResidualConvDropoutNormReLU (no dropout)."""

    def __init__(self, cin: int, cout: int, stride: tuple = (1, 1, 1)) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=True)
        self.norm1 = nn.InstanceNorm3d(cout, affine=True)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=True)
        self.norm2 = nn.InstanceNorm3d(cout, affine=True)
        self.conv3 = nn.Conv3d(cin, cout, 1, stride=stride, bias=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.norm1(self.conv1(x)))
        y = self.act(self.norm2(self.conv2(y)))
        y = y + self.conv3(x)
        return self.act(y)


class STUNetEncoder(nn.Module):
    def __init__(self, features: Sequence[int] = (32, 64, 128, 256, 512, 512),
                 strides: Sequence[tuple] | None = None, in_ch: int = 1,
                 levels: Sequence[int] = (1, 2, 3, 4)) -> None:
        super().__init__()
        if strides is None:
            strides = [(1, 1, 1)] + [(2, 2, 2)] * (len(features) - 1)
        self.features = list(features)
        self.strides = list(strides)
        self.levels = tuple(levels)
        blocks = []
        cin = in_ch
        for c, s in zip(features, strides):
            blocks.append(nn.Sequential(ResidualBlock3D(cin, c, stride=s)))
            cin = c
        self.conv_blocks_context = nn.ModuleList(blocks)

    @property
    def out_channels(self) -> List[int]:
        return [self.features[i] for i in self.levels]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs = []
        for i, blk in enumerate(self.conv_blocks_context):
            x = blk(x)
            if i in self.levels:
                outs.append(x)
        return outs


def build_stunet_encoder(checkpoint: str, *, levels: Sequence[int] = (1, 2, 3, 4),
                         in_ch: int = 1, verbose: bool = True) -> STUNetEncoder:
    enc = STUNetEncoder(levels=levels, in_ch=in_ch)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    sub = {k: v for k, v in sd.items() if k.startswith("conv_blocks_context.")}
    missing, unexpected = enc.load_state_dict(sub, strict=False)
    if verbose:
        print(f"[stunet] loaded {len(sub)} encoder tensors | missing={len(missing)} "
              f"unexpected={len(unexpected)}")
        if missing:
            print("   missing:", missing[:5])
    assert not missing, "STU-Net encoder weights did not match"
    return enc
