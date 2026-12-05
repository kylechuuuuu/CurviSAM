"""Full 3D benchmark: Dice, IoU, clDice, HD95 (mm) per dataset.

Writes runs/<name>/bench.json so the final table can be aggregated.
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.morphology import skeletonize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dla.data import load_volume
from scripts.train_fewshot import forward_logits

SPACING = (0.8, 0.8, 0.8)

p = argparse.ArgumentParser()
p.add_argument("--run-dir", required=True)
p.add_argument("--ckpt", default="ckpt/sam_med3d_turbo.pth")
p.add_argument("--datasets", default="tof_heldout,costa_ts_08mm,ixihh20_08mm,vascusynth_08mm")
p.add_argument("--n", type=int, default=100)
p.add_argument("--threshold", type=float, default=0.5)
p.add_argument("--exclude-train", action="store_true")
p.add_argument("--out", default=None)
a = p.parse_args()


def build(dec):
    if dec == "conv3d_attr":
        from dla.convdec_attr import build_sam3d_convdec_attr as B
        return B(checkpoint=a.ckpt), False
    if dec == "conv3d":
        from dla.convdec import build_sam3d_convdec as B
        return B(checkpoint=a.ckpt), False
    if dec == "unet3d":
        from monai.networks.nets import UNet
        return UNet(spatial_dims=3, in_channels=1, out_channels=1,
                    channels=(32, 64, 128, 256), strides=(2, 2, 2),
                    num_res_units=2, norm="instance"), True
    if dec == "csnet3d":
        from csnet3d_model import CSNet3D
        return CSNet3D(classes=1, channels=1), True
    if dec == "vesselfm":
        from monai.networks.nets import DynUNet
        return DynUNet(spatial_dims=3, in_channels=1, out_channels=1,
                       kernel_size=[[3, 3, 3]] * 6,
                       strides=[[1, 1, 1]] + [[2, 2, 2]] * 5,
                       upsample_kernel_size=[[2, 2, 2]] * 5,
                       filters=[32, 64, 128, 256, 320, 320], res_block=True), True
    from dla.model import build_sam3d_dla as B
    return B(checkpoint=a.ckpt), False


cfg = json.load(open(os.path.join(a.run_dir, "metrics.json")))
conf = cfg["config"]
dec = conf.get("decoder", "transformer")
model, simple = build(dec)
ck = torch.load(os.path.join(a.run_dir, "best.pth"), map_location="cpu")
sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
miss, _ = model.load_state_dict(sd, strict=False)
model = model.cuda().eval()
if hasattr(model, "set_dla"):
    model.set_dla(True)
_v = conf.get("variant", "dla")
if hasattr(model, "image_encoder") and hasattr(model.image_encoder, "internal_enabled"):
    if _v == "int":
        model.image_encoder.external_enabled = False
    elif _v == "ext":
        model.image_encoder.internal_enabled = False
print(f"[bench] variant={_v}", flush=True)
train_cases = set(cfg.get("train_cases", []))
print(f"[bench] {a.run_dir} dec={dec} missing={len(miss)}", flush=True)


def vf_norm(img, meta):
    raw = img * float(meta["std"]) + float(meta["mean"])
    lo, hi = np.percentile(raw, (1, 99))
    return np.clip((raw - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)


def predict(img, meta):
    xin = vf_norm(img, meta) if dec == "vesselfm" else img
    x = torch.from_numpy(xin)[None, None].cuda()
    with torch.no_grad():
        low = model(x) if simple else forward_logits(model, x)
    if low.shape[2:] != img.shape:
        low = F.interpolate(low, size=img.shape, mode="trilinear", align_corners=False)
    return torch.sigmoid(low)[0, 0].cpu().numpy() > a.threshold


def surface(m):
    if not m.any():
        return m
    return m & ~binary_erosion(m, iterations=1)


def metrics(pr, gt):
    inter = float((pr & gt).sum()); union = float((pr | gt).sum())
    dice = 2 * inter / max(float(pr.sum()) + float(gt.sum()), 1)
    iou = inter / max(union, 1)
    sk_p, sk_g = skeletonize(pr), skeletonize(gt)
    tprec = float((sk_p & gt).sum()) / max(float(sk_p.sum()), 1)
    tsens = float((sk_g & pr).sum()) / max(float(sk_g.sum()), 1)
    cld = 0.0 if (tprec + tsens) == 0 else 2 * tprec * tsens / (tprec + tsens)
    sp, sg = surface(pr), surface(gt)
    if not sp.any() or not sg.any():
        hd95 = 128 * 0.8
    else:
        d_to_gt = distance_transform_edt(~sg, sampling=SPACING)
        d_to_pr = distance_transform_edt(~sp, sampling=SPACING)
        hd95 = float(np.percentile(np.concatenate([d_to_gt[sp], d_to_pr[sg]]), 95))
    return dice, iou, cld, hd95


out = {"run": a.run_dir, "decoder": dec, "datasets": {}}
for ds in a.datasets.split(","):
    if ds == "tof_heldout":
        d = "data/tof_mra_08mm"
        cases = [c for c in json.load(open(os.path.join(d, "index.json")))["cases"]
                 if c.get("ok", True) and c["case"] not in train_cases]
    else:
        d = os.path.join("data", ds)
        if not os.path.exists(os.path.join(d, "index.json")):
            print(f"{ds} missing"); continue
        cases = [c for c in json.load(open(os.path.join(d, "index.json")))["cases"]
                 if c.get("ok", True)]
        if a.exclude_train:
            cases = [c for c in cases if c["case"] not in train_cases]
    cases = cases[:a.n]
    rows = []
    for c in cases:
        img, gt, meta = load_volume(os.path.join(d, c["file"]))
        pr = predict(img, meta)
        rows.append(metrics(pr, gt > 0))
    arr = np.array(rows)
    out["datasets"][ds] = {"n": len(rows), "dice": arr[:, 0].mean(),
                           "iou": arr[:, 1].mean(), "cldice": arr[:, 2].mean(),
                           "hd95": arr[:, 3].mean(),
                           "hd95_std": arr[:, 3].std()}
    print(f"{ds:16s} n={len(rows):3d} Dice {arr[:,0].mean():.2f} "
          f"IoU {arr[:,1].mean():.2f} clDice {arr[:,2].mean():.2f} "
          f"HD95 {arr[:,3].mean():.2f}", flush=True)

dst = a.out or os.path.join(a.run_dir, "bench.json")
json.dump(out, open(dst, "w"), indent=1)
print("[bench] saved", dst, flush=True)
