"""MedNeXt (ConvNeXt-3D U-Net) as a frozen multi-scale encoder.

Weights come from an nnU-Net-v1 MedNeXt checkpoint (`mednext_bratsmets.model`,
4-channel input).  The 4-channel stem is reduced to 1 channel by averaging, which
keeps the pretrained filters' response and is the standard trick for adapting a
multi-modal checkpoint to a single-channel volume.

Encoder path (matching MedNextV1.MedNeXt.forward):
    stem -> enc_block_0 -> down_0 -> enc_block_1 -> ... -> bottleneck
Skips used here: 1/2, 1/4, 1/8, 1/16.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_MED = os.path.join(os.path.dirname(_HERE), "third_party", "mednext")
if _MED not in sys.path:
    sys.path.insert(0, _MED)


class MedNeXtEncoder(nn.Module):
    def __init__(self, net: nn.Module, channels=None) -> None:
        super().__init__()
        self.net = net
        self._channels = channels

    @property
    def out_channels(self):
        if self._channels is None:
            raise RuntimeError("channels not probed yet")
        return self._channels

    def probe(self, x: torch.Tensor):
        with torch.no_grad():
            feats = self.forward(x)
        self._channels = [f.shape[1] for f in feats]
        return feats

    def forward(self, x: torch.Tensor):
        n = self.net
        x = n.stem(x)
        x0 = n.enc_block_0(x)
        x = n.down_0(x0)
        x1 = n.enc_block_1(x)
        x = n.down_1(x1)
        x2 = n.enc_block_2(x)
        x = n.down_2(x2)
        x3 = n.enc_block_3(x)
        x = n.down_3(x3)
        xb = n.bottleneck(x)
        return [x1, x2, x3, xb]


def build_mednext_encoder(checkpoint: str, *, exp_r=(3, 4, 8, 8, 8, 8, 8, 4, 3),
                          n_channels: int = 32, kernel_size: int = 5,
                          block_counts=(3, 4, 8, 8, 8, 8, 8, 4, 3),
                          in_ch: int = 1, verbose: bool = True) -> MedNeXtEncoder:
    from nnunet_mednext.network_architecture.mednextv1.MedNextV1 import MedNeXt

    net = MedNeXt(in_channels=4, n_channels=n_channels, n_classes=5,
                  exp_r=list(exp_r), kernel_size=kernel_size,
                  deep_supervision=False, do_res=True, do_res_up_down=True,
                  block_counts=list(block_counts))
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    sd = {k: v for k, v in sd.items() if "num_batches_tracked" not in k
          and k != "dummy_tensor"}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if verbose:
        print(f"[mednext] loaded={len(sd)} missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("   missing:", missing[:8])
        if unexpected:
            print("   unexpected:", unexpected[:8])

    # 4-channel stem -> 1 channel (mean over the modality dimension)
    with torch.no_grad():
        w = net.stem.weight.mean(dim=1, keepdim=True)
        bias = net.stem.bias.clone()
        net.stem = nn.Conv3d(1, w.shape[0], 1, bias=True)
        net.stem.weight.copy_(w)
        net.stem.bias.copy_(bias)
    if verbose:
        print(f"[mednext] stem adapted 4ch -> 1ch: {tuple(net.stem.weight.shape)}")

    enc = MedNeXtEncoder(net)
    enc.probe(torch.zeros(1, in_ch, 64, 64, 64))
    if verbose:
        print(f"[mednext] level channels {enc.out_channels}")
    return enc
