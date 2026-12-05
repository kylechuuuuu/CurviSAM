# CurveDUO

Prompt-free curvilinear-structure segmentation with a frozen SAM, in 2D and 3D.

## 1. Final 2D architecture

| Component | Choice |
|---|---|
| Backbone | frozen SAM ViT-L |
| Dual-level adapter | 24 internal (MLP residual) + 24 external (block boundary), r=0.1, d=102 |
| up_proj init | zero |
| Attribute decoder | centerline + radius + boundary SDF at 512, explicit tube rendering, zero-init residuals |
| Precision term | Tversky, `w_prec=0.5, α=0.8, β=0.2` |
| SWA | average of the last 5 validation snapshots |
| Adaptive rank (**inference only**) | 18-image contribution spectrum → SVD output-subspace rank, r≈0.40; checkpoint untouched, **no retraining** |
| Training-time ABM (FiLM) | implemented (`--use_adaptive_scale 1`), **not used in the released model** |
| Layer deletion | not used |

> **Naming note.** `r` is used for two different things:
> * `--adapter_dim_ratio` — the adapter bottleneck ratio, **fixed at training time**;
> * the **rank budget** — the fraction of each adapter's output subspace kept at
>   **inference time** (1.0 = full rank, 0.40 = 40%).
>
> They are not interchangeable, and the rank budget can only be applied to a
> checkpoint whose `--adapter_dim_ratio` matches.

## 2. Final 2D results (1 seed, 18 training images)

| Model | DSCA | ROAD | Adapter params |
|---|---:|---:|---:|
| v16 baseline | 0.7213 | 0.5056 | 10.03 M |
| **CurveDUO (final)** | **0.7295** | **0.5398** | 10.03 M |
| + SVD rank 0.40 (inference) | 0.7284 | 0.5382 | 7.23 M (−28%) |

DSCA = Base-Unseen (coronary DSA), ROAD = Novel-Unseen (retinal arteries).
Dice at threshold 0.5, no test-time adaptation. Total trainable parameters: 17.28 M (5.31% of the backbone).
The SVD row is produced at inference from the **same** checkpoint; it is a
deployment option, not a separately trained model.

## 3. Repository

```
2D/    frozen ViT-L + dual-level adapters + attribute decoder + rank calibration
3D/    native 3D: SAM-Med3D ViT + 3D dual-level adapters + Conv3d attribute decoder
```

## 4. Quick start (2D)

```bash
cd 2D

# fine-tune on 18 images (Tversky + SDF + SWA)
python train_sam.py \
  --data_root ../datasets/eee --checkpoint ../sam_vit_l_0b3195.pth \
  --adapter_dim_ratio 0.1 --use_sdf 1 \
  --use_adaptive_scale 0 --use_topk_selector 0 \
  --w_prec 0.5 --prec_alpha 0.8 --prec_beta 0.2 \
  --epochs 100 --val_interval 10 --swa_last 5 \
  --output_weights work/best.pth --swa_weights work/swa.pth

# evaluate
python eval_dice.py --data_root ../datasets/DSCA \
  --trained_weights work/swa.pth --output_dir results/DSCA --use_sdf 1
```

### Adaptive rank at deployment (inference only)

`rank_calib.py` computes the per-adapter contribution spectrum from the 18
training images; `rank_v2.py` applies it **without any training**: the low-rank
projection is folded into each adapter's `up_proj`, or low-contribution channels
are masked. The checkpoint itself is not modified. SVD rank reduction is the
recommended setting; `mask` is kept for comparison only.

```bash
TASKS="svd:importance:1.0:DSCA,svd:importance:0.7:DSCA,svd:importance:0.4:DSCA"
TASKS="$TASKS,svd:importance:1.0:ROAD,svd:importance:0.7:ROAD,svd:importance:0.4:ROAD"

python rank_v2.py --ckpt work/swa.pth --use_sdf 1 --adapter_dim_ratio 0.1 \
  --tasks "$TASKS"
```

Each task is `pruner:allocator:budget:dataset`; `budget` is the fraction of the
adapter rank kept (1.0 = full rank). The command re-calibrates once and then
evaluates every budget, so a full budget-vs-Dice curve costs one calibration.

### Two different "adaptive" mechanisms — do not confuse them

| | Deployment rank calibration | Training-time ABM (FiLM) |
|---|---|---|
| When | inference only | training |
| What | per-adapter rank `k_l` from the 18-image contribution spectrum; SVD projection folded into `up_proj` | per-image, per-layer gains `γ` on the `r` bottleneck channels of Adapter-I |
| Code | `rank_calib.py`, `rank_v2.py` | `--use_adaptive_scale 1` in `train_sam.py` |
| Retraining | none; checkpoint untouched | required |
| Released model | used (rank ≈ 0.40 recommended) | **not used** |

`rank_calib.build()` constructs the model with `use_adaptive_scale=False`, so
`rank_v2.py` must be run on a checkpoint trained with ABM off. To rank-prune an
ABM-on checkpoint, add a `--use_adaptive_scale` flag to both the builder and the
CLI so the FiLM weights are loaded.

## 5. 3D

`3D/` is native 3D: the frozen SAM-Med3D 3D ViT with 3D dual-level adapters and a
Conv3d attribute decoder. Clone SAM-Med3D into `3D/third_party/` first.

```bash
cd 3D
python scripts/prepare_data.py --raw-dir data/TOF-MRA --out-dir data/tof_mra_08mm --spacing 0.8
python scripts/train_fewshot.py --data-dir data/tof_mra_08mm \
  --ckpt ckpt/sam_med3d_turbo.pth --k 10 --n-test 10 \
  --decoder conv3d_attr --conv-stem 1 --variant dla \
  --epochs 40 --lr 1e-3 --adapter-lr 3e-4 --run-name tof08_attr
python scripts/rank_calib_3d.py --run-dir runs/tof08_attr --budgets 1.0,0.6,0.4
```

`rank_calib_3d.py` is the 3D counterpart of the deployment rank calibration: it
compares the full adapter with rank-reduced variants at inference and writes the
budget sweep next to the run, with the same "no retraining" contract.

## 6. Pluggable attribute decoder (new)

The centreline / width branch can be attached to the decoder in several ways.
All variants share the same frozen encoder; only the zero-initialised residual
and its injection point differ.

| `--curve_mode` | injection point | residual form |
|---|---|---|
| `integrated` | 512 attribute features | original v17 decoder (`geo_fuse` + `fusion_head` + `refiner`) |
| `adapter` | mask logits | tube render -> `mask = base + dmask` (add `--adapter_use_feat 1` for the 1/4 feature hook) |
| `fusion` | `upscaled_embedding` | tube render -> `f = f + df` |
| `split` | `upscaled_embedding` | centre and width get **separate** residuals |
| `indep` | `upscaled_embedding` | encoder-token-only branches (0.04 M) |
| `fig` | `upscaled_embedding` | two attribute decoders (0.48 M) |
| `aux` | none | heads supervised only, discarded at inference |

All residuals are zero-initialised, so inserting or removing the adapter is an
exact no-op at initialisation. The encoder dual-level adapters are unchanged.
`--adapter_feat_kind {src,up}` selects the 1/4 token feature or the 256-res
decoder feature; attribute losses are detached from the trunk.

Core 5-domain Dice (mean of 2 seeds where available; DSCA / ROAD / FIVES / XCAD / CRACK):

| variant | DSCA | ROAD | mean |
|---|---:|---:|---:|
| `adapter` + 1/4 feat (`ad_ft2`) | 72.74 | **54.42** | **70.28** |
| `adapter` (`ad_img`) | 71.25 | 54.02 | 70.24 |
| `fig` (encoder-only, 0.48 M) | 72.02 | 51.10 | 69.78 |
| `split` | 72.01 | 52.64 | 69.68 |
| `integrated` (released v17) | 72.07 | 51.81 | 69.54 |
| `aux` (no injection) | 72.68 | 50.68 | — |

The same plug-ins are available in 3D (`3D/scripts/train_fewshot.py --variant
{int,ext}`, `3D/scripts/train_long.py --variant {dla,int,ext,nogeo}`, and
`3D/scripts/train_backbone.py --attr 1` for third-party backbones).

## 7. Data layout

```
datasets/
  eee/      train/{images,masks}  val/{images,masks}    # 18 annotated images
  DSCA/     images/  masks/                             # Base-Unseen test split
  ROAD/     images/  masks/                             # Novel-Unseen test split
```

## Reference

Built on [Segment Anything](https://github.com/facebookresearch/segment-anything)
and [SAM-Med3D](https://github.com/uni-medical/SAM-Med3D).
