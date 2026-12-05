"""Few-shot training for multi-scale 3D backbones (STU-Net / SwinUNETR) with the
dual-level adapter.

Frozen pretrained encoder + dual-level adapters + 3D conv decoder.
Same protocol as the SAM-Med3D runs: k train volumes, n_test disjoint test
volumes, `epochs` passes, weights selected by best TRAIN Dice, one test pass.

  python scripts/train_backbone.py --backbone stunet --variant dla \
      --data-dir data/tof_mra_08mm --k 10 --n-test 10 --epochs 40 \
      --split-seed 0 --run-name tof08_stunet_dla_s0

variants: dec (decoder only) | int (internal adapters) | dla (internal + external)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dla.data import load_volume                       # noqa: E402
from dla.metrics import dice                           # noqa: E402
from dla.multiscale import AdaptedSegmenter, count_trainable  # noqa: E402
from dla.stunet import build_stunet_encoder            # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", choices=["stunet", "swin", "mednext"], default="stunet")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--run-name", required=True)
    p.add_argument("--variant", choices=["dec", "int", "dla"], default="dla")
    p.add_argument("--attr", type=int, default=0)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--n-test", type=int, default=10)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--adapter-ratio", type=float, default=0.25)
    p.add_argument("--stem-ch", type=int, default=32)
    p.add_argument("--pos-weight", type=float, default=5.0)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--save-ckpt", type=int, default=1)
    return p.parse_args()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def split_cases(index, k, n_test, seed):
    idx = list(range(len(index)))
    random.Random(seed).shuffle(idx)
    rest = idx[k:]
    if n_test > 0:
        rest = rest[:n_test]
    return [index[i] for i in idx[:k]], [index[i] for i in sorted(rest)]


def build_model(args, device):
    if args.backbone == "stunet":
        ck = args.ckpt or "ckpt/stunet_feta21_base.model"
        enc = build_stunet_encoder(ck, levels=(1, 2, 3, 4))
    elif args.backbone == "mednext":
        from dla.mednext import build_mednext_encoder
        ck = args.ckpt or "ckpt/mednext_bratsmets.model"
        enc = build_mednext_encoder(ck)
    else:
        from dla.monai_backbones import build_swinunetr_encoder
        ck = args.ckpt or "ckpt/swinunetr_btcv.pt"
        enc = build_swinunetr_encoder(ck)
    model = AdaptedSegmenter(
        enc, enc.out_channels, adapter_ratio=args.adapter_ratio, stem_ch=args.stem_ch,
        use_internal=args.variant in ("int", "dla"),
        use_external=args.variant == "dla", use_attr=bool(args.attr))
    return model.to(device)


@torch.no_grad()
def evaluate(model, cases, data_dir, device):
    model.eval()
    per, ds = [], []
    for c in cases:
        img, seg, _ = load_volume(os.path.join(data_dir, c["file"]))
        x = torch.from_numpy(img)[None, None].to(device)
        low = model(x)
        if isinstance(low, dict):
            low = low["masks"]
        prob = torch.sigmoid(F.interpolate(low, size=seg.shape, mode="trilinear",
                                           align_corners=False))
        pred = (prob[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
        d = dice(pred, seg)
        per.append({"case": c["case"], "dice": float(d)})
        ds.append(d)
    return {"dice_mean": float(np.mean(ds)), "dice_std": float(np.std(ds)),
            "dice_median": float(np.median(ds)), "n_test": len(ds), "per_case": per}


def augment(img, seg, rng):
    for ax in (2, 3, 4):
        if rng.random() < 0.5:
            img = torch.flip(img, dims=(ax,)); seg = torch.flip(seg, dims=(ax,))
    k = rng.randrange(4)
    if k:
        img = torch.rot90(img, k, dims=(3, 4)); seg = torch.rot90(seg, k, dims=(3, 4))
    return img, seg


def soft_dice(prob, target, eps=1e-6):
    return 1 - (2 * (prob * target).sum()) / (prob.sum() + target.sum() + eps)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    index = json.load(open(os.path.join(args.data_dir, "index.json")))["cases"]
    train_cases, test_cases = split_cases(index, args.k, args.n_test, args.split_seed)
    out_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(out_dir, exist_ok=True)

    model = build_model(args, device)
    params, n_tr, n_tot = count_trainable(model, adapters=args.variant != "dec",
                                          decoder=True)
    if args.variant == "dec":
        model.set_dla(False)
    print(f"[train] {args.backbone} variant={args.variant} trainable={n_tr/1e6:.2f}M "
          f"/ {n_tot/1e6:.2f}M | k={len(train_cases)} test={len(test_cases)}", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * max(1, len(train_cases))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)

    train_data = []
    for c in train_cases:
        img, seg, _ = load_volume(os.path.join(args.data_dir, c["file"]))
        train_data.append((torch.from_numpy(img)[None, None],
                           torch.from_numpy(seg.astype(np.float32))[None, None]))

    pos_weight = torch.tensor(args.pos_weight, device=device)
    rng = random.Random(args.seed)
    best = {"dice": -1.0, "epoch": 0, "state": None}
    t0, it = time.time(), 0
    model.train()
    for ep in range(1, args.epochs + 1):
        order = list(range(len(train_data))); rng.shuffle(order)
        for idx in order:
            it += 1
            img, seg = train_data[idx]
            img, seg = augment(img.clone(), seg.clone(), rng)
            img, seg = img.to(device), seg.to(device)
            out = model(img)
            low = out["masks"] if isinstance(out, dict) else out
            target = F.interpolate(seg, size=low.shape[2:], mode="trilinear",
                                   align_corners=False)
            bce = F.binary_cross_entropy_with_logits(low, target, pos_weight=pos_weight)
            loss = bce + soft_dice(torch.sigmoid(low), target)
            if isinstance(out, dict):
                from dla.curve_data_3d import derive_fields_3d
                f = derive_fields_3d(seg[0, 0].detach().cpu().numpy(), sdf_trunc=2.0)
                at = {k: torch.from_numpy(v)[None, None].to(device) for k, v in f.items()}
                c = out["skeleton"]
                loss = loss + 0.3 * (F.binary_cross_entropy_with_logits(c, at["skel"])
                                     + soft_dice(torch.sigmoid(c), at["skel"]))
                band = at["band"]
                loss = loss + 0.3 * (F.smooth_l1_loss(out["width"] * band, at["width"] * band,
                                                      reduction="sum")
                                     / band.sum().clamp_min(1.0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
        tr = evaluate(model, train_cases, args.data_dir, device)
        if tr["dice_mean"] > best["dice"]:
            best = {"dice": tr["dice_mean"], "epoch": ep,
                    "state": copy.deepcopy({k: v.detach().cpu()
                                            for k, v in model.state_dict().items()})}
        print(f"  ep {ep:2d} (it {it:4d}) loss {loss.item():.4f} train {tr['dice_mean']:.4f}"
              f" | best {best['dice']:.4f} @ep{best['epoch']} | {it/(time.time()-t0):.2f} it/s",
              flush=True)
        model.train()

    if best["state"] is not None:
        model.load_state_dict(best["state"], strict=True)
    test = evaluate(model, test_cases, args.data_dir, device)
    print(f"\n== {args.run_name} ==\n  {args.backbone} {args.variant} k={len(train_cases)} "
          f"| best_train={best['dice']:.4f} (ep {best['epoch']}) -> TEST {test['dice_mean']:.4f} "
          f"(median {test['dice_median']:.4f})", flush=True)

    if args.save_ckpt and best["state"] is not None:
        keep = {n for n, p in model.named_parameters() if p.requires_grad}
        sd = {k: v for k, v in best["state"].items() if k in keep}
        torch.save({"state_dict": sd, "config": vars(args)}, os.path.join(out_dir, "best.pth"))
    json.dump({"run": args.run_name, "config": vars(args), "prompt": "none",
               "train_cases": [c["case"] for c in train_cases],
               "test_cases": [c["case"] for c in test_cases],
               "n_train": len(train_cases), "n_test": test["n_test"],
               "trainable_params": n_tr, "selected_epoch": best["epoch"],
               "best_train_dice": best["dice"], **test},
              open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
