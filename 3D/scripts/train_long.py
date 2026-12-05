"""Faster / longer native-3D training with cached attribute targets.

The only changes vs train_fewshot.py:
  1. attribute targets (centreline / radius / SDF / band) are derived once per
     volume instead of every iteration -> ~5x faster steps;
  2. 120 epochs by default (2160 steps instead of 720);
  3. light photometric augmentation (gamma / intensity scale) on top of flips.
The model, loss weights and optimiser stay identical.
"""
import argparse, json, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dla.data import load_volume
from dla.curve_data_3d import derive_fields_3d
from scripts.train_fewshot import split_cases, shift, soft_dice

p = argparse.ArgumentParser()
p.add_argument("--data-dir", default="data/tof_mra_08mm")
p.add_argument("--ckpt", default="ckpt/sam_med3d_turbo.pth")
p.add_argument("--k", type=int, default=18)
p.add_argument("--split-seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=120)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--adapter-lr", type=float, default=3e-4)
p.add_argument("--adapter-ratio", type=float, default=0.25)
p.add_argument("--levels", default="0,3,6,9,11")
p.add_argument("--pos-weight", type=float, default=5.0)
p.add_argument("--shift-aug", type=int, default=4)
p.add_argument("--run-name", default="long_tof_k18")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--gpu", type=int, default=0)
p.add_argument("--variant", choices=["dla", "int", "ext", "nogeo"], default="dla")
p.add_argument("--out-dir", default="runs")
a = p.parse_args()

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = torch.device(f"cuda:{a.gpu}")
out_dir = os.path.join(a.out_dir, a.run_name)
os.makedirs(out_dir, exist_ok=True)

cases = [c for c in json.load(open(os.path.join(a.data_dir, "index.json")))["cases"]
         if c.get("ok", True)]
train, test = split_cases(cases, a.k, 0, a.split_seed)
print(f"[long] train={len(train)} test={len(test)}", flush=True)

# ---- load volumes + cache attribute targets ----
data = []
t0 = time.time()
for c in train:
    img, seg, _ = load_volume(os.path.join(a.data_dir, c["file"]))
    f = derive_fields_3d(seg, sdf_trunc=2.0)
    data.append({
        "img": torch.from_numpy(img)[None, None],
        "seg": torch.from_numpy(seg.astype(np.float32))[None, None],
        "skel": torch.from_numpy(f["skel"])[None, None],
        "band": torch.from_numpy(f["band"])[None, None],
        "width": torch.from_numpy(f["width"])[None, None],
        "sdf": torch.from_numpy(f["sdf"])[None, None],
    })
print(f"[long] cached {len(data)} volumes in {time.time()-t0:.1f}s", flush=True)

from dla.convdec_attr import build_sam3d_convdec_attr
from dla.convdec import build_sam3d_convdec, trainable_conv

levels = tuple(int(v) for v in a.levels.split(","))
if a.variant == "nogeo":
    model = build_sam3d_convdec(checkpoint=a.ckpt, adapter_ratio=a.adapter_ratio,
                                ext_levels=levels, use_stem=True).to(dev)
else:
    model = build_sam3d_convdec_attr(checkpoint=a.ckpt, adapter_ratio=a.adapter_ratio,
                                     ext_levels=levels, use_stem=True).to(dev)
if a.variant == "int":
    model.image_encoder.external_enabled = False
elif a.variant == "ext":
    model.image_encoder.internal_enabled = False
_, n_train, n_total = trainable_conv(model, adapters=True)
print(f"[long] trainable={n_train/1e6:.2f}M / {n_total/1e6:.2f}M", flush=True)

is_dec = lambda n: n.startswith("decoder.")
dec = [q for n, q in model.named_parameters() if q.requires_grad and is_dec(n)]
ad = [q for n, q in model.named_parameters() if q.requires_grad and not is_dec(n)]
opt = torch.optim.AdamW([{"params": dec, "lr": a.lr},
                         {"params": ad, "lr": a.adapter_lr}], weight_decay=0.01)
total = a.epochs * len(data)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
pos_weight = torch.tensor(a.pos_weight, device=dev)


def dice_of(prob, gt, thr=0.5):
    p = prob > thr
    inter = float((p & gt).sum())
    return 2 * inter / max(float(p.sum()) + float(gt.sum()), 1)


def aug(d, rng):
    img, seg = d["img"].clone(), d["seg"].clone()
    fld = {k: d[k].clone() for k in ("skel", "band", "width", "sdf")}
    img, seg = shift(img, seg, a.shift_aug if rng.random() < 0.5 else 0, rng)
    axes = []
    for ax in (2, 3, 4):
        if rng.random() < 0.5:
            axes.append(ax)
    k = rng.randrange(4)
    for t in [img, seg] + list(fld.values()):
        for ax in axes:
            t.copy_(torch.flip(t, dims=(ax,)))
        if k:
            t.copy_(torch.rot90(t, k, dims=(3, 4)))
    if rng.random() < 0.5:
        g = 0.8 + 0.5 * rng.random()
        img = torch.clamp(img, min=0) ** g
    if rng.random() < 0.5:
        img = img * (0.85 + 0.3 * rng.random()) + (rng.random() - 0.5) * 0.3
    return img, seg, fld


best = -1.0
it = 0
t0 = time.time()
model.train()
for ep in range(1, a.epochs + 1):
    rng = random.Random(a.seed * 1000 + ep)
    order = list(range(len(data)))
    rng.shuffle(order)
    losses, dices = [], []
    for i in order:
        it += 1
        img, seg, f = aug(data[i], rng)
        img, seg = img.to(dev), seg.to(dev)
        out = model(img)
        low = out["masks"] if isinstance(out, dict) else out
        target = F.interpolate(seg, size=low.shape[2:], mode="trilinear",
                               align_corners=False)
        loss = (F.binary_cross_entropy_with_logits(low, target, pos_weight=pos_weight)
                + soft_dice(torch.sigmoid(low), target))
        if isinstance(out, dict):
            at = {k: v.to(dev) for k, v in f.items()}
            c = out["skeleton"]
            loss = loss + 0.3 * (F.binary_cross_entropy_with_logits(c, at["skel"])
                                 + soft_dice(torch.sigmoid(c), at["skel"]))
            band = at["band"]
            loss = loss + 0.3 * (F.smooth_l1_loss(out["width"] * band, at["width"] * band,
                                                  reduction="sum") / band.sum().clamp_min(1.0))
            valid = (at["sdf"].abs() < 2.0).float()
            loss = loss + 0.2 * (F.smooth_l1_loss(out["sdf"] * valid, at["sdf"] * valid,
                                                  reduction="sum") / valid.sum().clamp_min(1.0))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        losses.append(float(loss))
        with torch.no_grad():
            dices.append(dice_of(torch.sigmoid(low)[0, 0] > 0.5, target[0, 0] > 0.5))
    td = float(np.mean(dices))
    if ep % 5 == 0 or ep == 1:
        print(f"  ep {ep:3d} loss {np.mean(losses):.4f} train_dice {td:.4f} "
              f"| {it/max(time.time()-t0,1e-6):.2f} it/s", flush=True)
    if td > best:
        best = td
        trainable_sd = {n: q.detach().cpu() for n, q in model.named_parameters()
                        if q.requires_grad}
        torch.save({"state_dict": trainable_sd, "partial": True,
                    "config": {"decoder": ("conv3d" if a.variant == "nogeo" else "conv3d_attr"), "variant": a.variant, "k": a.k}},
                   os.path.join(out_dir, "best.pth"))
json.dump({"config": {"data_dir": a.data_dir, "k": a.k, "n_test": 0,
                      "variant": a.variant, "decoder": ("conv3d" if a.variant == "nogeo" else "conv3d_attr"),
                      "epochs": a.epochs, "lr": a.lr, "run_name": a.run_name,
                      "seed": a.seed},
           "train_cases": [c["case"] for c in train],
           "test_cases": [c["case"] for c in test],
           "best_train_dice": best, "params": n_train},
          open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)

model.eval()
ds = []
with torch.no_grad():
    for c in test:
        img, seg, _ = load_volume(os.path.join(a.data_dir, c["file"]))
        x = torch.from_numpy(img)[None, None].to(dev)
        _o = model(x); prob = torch.sigmoid(_o["masks"] if isinstance(_o, dict) else _o)[0, 0].cpu().numpy()
        ds.append(dice_of(prob > 0.5, seg > 0))
print(f"[long] TEST dice={np.mean(ds):.4f} (median {np.median(ds):.4f}) n={len(ds)}", flush=True)
