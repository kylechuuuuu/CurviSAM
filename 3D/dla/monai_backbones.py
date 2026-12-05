"""SwinUNETR (MONAI) as a frozen multi-scale encoder -- the VoCo architecture slot.

VoCo is a SwinUNETR with volume-contrastive pretraining; its official weights live
on Google Drive.  This wrapper loads the public MONAI SwinUNETR-BTCV checkpoint
instead so the pipeline can be validated; dropping in a VoCo checkpoint later is a
one-line path change (same swinViT keys).

Feature pyramid: 1/2 (48), 1/4 (96), 1/8 (192), 1/16 (384) -- four scales of the
Swin ViT, already finer than SAM-Med3D's single 1/16 scale.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SwinEncoder(nn.Module):
    def __init__(self, swin_vit: nn.Module, channels=(48, 96, 192, 384)) -> None:
        super().__init__()
        self.swin = swin_vit
        self._channels = list(channels)

    @property
    def out_channels(self):
        return self._channels

    def forward(self, x: torch.Tensor):
        hs = self.swin(x, normalize=True)
        # 5th level is 1/32 (4^3 at 128^3) -- too coarse to be useful, dropped
        return list(hs)[: len(self._channels)]


def build_swinunetr_encoder(checkpoint: str, *, feature_size: int = 48,
                            img_size=(128, 128, 128), in_ch: int = 1,
                            use_checkpoint: bool = False, verbose: bool = True) -> SwinEncoder:
    from monai.networks.nets import SwinUNETR

    net = SwinUNETR(in_channels=in_ch, out_channels=1,
                    feature_size=feature_size, use_checkpoint=use_checkpoint,
                    spatial_dims=3, use_v2=False)
    sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(sd, dict):
        for key in ("state_dict", "net", "model", "swin_unetr"):
            if key in sd and isinstance(sd[key], dict):
                sd = sd[key]
                break
    # normalise common checkpoint wrappers (module./network./model.) and key prefix
    clean = {}
    for k, v in sd.items():
        kk = k
        changed = True
        while changed:                      # strip wrappers like module.backbone.
            changed = False
            for pre in ("module.", "backbone.", "network.", "model.", "swinunetr."):
                if kk.startswith(pre):
                    kk, changed = kk[len(pre):], True
        clean[kk] = v
    sub = {k[len("swinViT."):]: v for k, v in clean.items() if k.startswith("swinViT.")}
    missing, unexpected = net.swinViT.load_state_dict(sub, strict=False)
    if verbose:
        print(f"[swin] swinViT tensors={len(sub)} missing={len(missing)} "
              f"unexpected={len(unexpected)}")
        if missing:
            print("   missing:", missing[:6])
    assert len(missing) == 0, "SwinUNETR weights did not match"
    ch = [feature_size * (2 ** i) for i in range(4)]
    return SwinEncoder(net.swinViT, ch)
