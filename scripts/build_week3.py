"""Generates Week3_Imbalance_Augmentation_Triplet.ipynb (run: uv run python scripts/build_week3.py)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
FINDINGS = ROOT / "scripts" / "week3_findings.md"      # written after a verified run; omitted if absent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# MPALA — Week 3: Class Imbalance & Deep Embedding Learning
**DSA4050A Deep Learning for Computer Vision — Term Project**
**Team:** Lesala (Student A) · Calvin Gacheru (Student B)

| Deliverable | Section | Owner |
|---|---|---|
| Weighted Cross-Entropy (WCE): loss and weight-vector calculation | §3 | Lesala (A) |
| Heavy augmentation: rotation ±15°, horizontal flip, brightness jitter, Gaussian blur, blackout masks, salt-and-pepper noise | §4 | Calvin (B) |
| Triplet Loss / FaceNet: L2-normalised **128-d** embeddings | §5 | Calvin (B) |
| Partial fine-tuning of ResNet50 with triplet loss and heavy augmentation | §7 | Calvin (B) |
| **Comparative ablation table**: accuracy before vs after WCE and augmentation | §8 | Both |

**Running locally.** `uv sync`, then run this notebook with the "Python 3.11 (mpala)" kernel. Week 2 must have run first. Week 3 reads:
- the crops and the fit/holdout split from `outputs/week2/`
- the cached ResNet50 features from `~/mpala_data/week2/features/`

**Resumable.** Augmented features, checkpoints and embeddings are cached under `~/mpala_data/week3/`. The fine-tune saves a checkpoint after every epoch and resumes from it. Tables and figures go to `outputs/week3/`.
""")

md(r"""
### Compute plan for a CPU-only machine

Fine-tuning ResNet50 fully took about 1,340 ms per training image at 300 px on this 4-core CPU, roughly one hour per epoch. Five fully fine-tuned runs of 30 epochs each would take about a week. The ablation is therefore split in two parts:

| Part | Runs | How it is trained | Why |
|---|---|---|---|
| Ablation grid | A–F | The same head as Week 2, trained on **cached features of the frozen ImageNet ResNet50** (300 px, CLAHE + unsharp) | Each run takes seconds, so every factor can be compared over 50 epochs with nothing else changed |
| Fine-tuning | G | ResNet50 **`layer4` + FaceNet head** trained end to end on images (224 px), heavy augmentation, triplet loss, 10 epochs | Covers fine-tuning the backbone together with augmentation and triplet loss |

**Augmentation with a frozen backbone.** A frozen backbone gives the same features for the same image, so augmentation can be computed ahead of time:
1. Every fit image is augmented several times with the full augmentation pipeline (§4).
2. Features are extracted once for every augmented copy.
3. In each epoch, every image uses one randomly chosen copy.

This is offline augmentation. It sees a fixed number of variants per image instead of a new one every epoch. Run G applies augmentation online.
""")

md("## 1. Setup & configuration")

code(r"""
import os, json, time, random, shutil, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
from IPython.display import display, Code
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mpala import config
from mpala.config import SEED, NUM_WORKERS

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.max_columns", 50)
config.seed_everything(SEED)
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
DEVICE = "cpu"

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_ROOT  = config.DATA_ROOT
WEEK2_DIR  = config.OUTPUT_ROOT / "week2"
OUTPUT_DIR = config.week_dir(3)
FIG_DIR    = OUTPUT_DIR / "figures"
WORK_DIR   = DATA_ROOT / "week3"
FEAT_DIR   = WORK_DIR / "features"
RUNS_DIR   = WORK_DIR / "runs"
CROPS_DIR  = DATA_ROOT / "crops_300"
for d in (FEAT_DIR, RUNS_DIR, OUTPUT_DIR / "runs", OUTPUT_DIR / "per_class"):
    d.mkdir(parents=True, exist_ok=True)

# ── Shared settings ────────────────────────────────────────────────────────
ARCH        = "resnet50"
FEAT_NAME   = "resnet50_enhanced"     # Week 2 feature cache: frozen ResNet50, 300 px, CLAHE + unsharp
CROP_SIZE   = 300
HEAD_EPOCHS = 50                      # same as the Week 2 baselines
N_AUG_VIEWS = 4                       # augmented copies of every fit image (offline augmentation)
WCE_SCHEME  = "inverse"               # "inverse" | "inverse_sqrt" | "effective" (see §3)
EMBED_DIM   = 128                     # FaceNet embedding size
MARGIN      = 0.2                     # triplet margin α
MINING      = "batch_hard"            # "batch_hard" (Hermans et al. 2017) | "semi_hard" (Schroff et al. 2015)
PK          = (16, 4)                 # triplet batch = P animals × K images

CE_OPT  = dict(optimizer="sgd",  lr=0.05, scheduler="cosine", batch_size=64)   # = Week 2 resnet50_enhanced_sgd
TRI_OPT = dict(optimizer="adam", lr=1e-3, scheduler="cosine")

RUNS = [
    # name              loss        heavy augmentation
    dict(name="A_ce",           loss="ce",      augment=False),
    dict(name="B_wce",          loss="wce",     augment=False),
    dict(name="C_ce_aug",       loss="ce",      augment=True),
    dict(name="D_wce_aug",      loss="wce",     augment=True),
    dict(name="E_triplet_aug",  loss="triplet", augment=True),
    dict(name="F_triplet",      loss="triplet", augment=False),
]

# ── Partial fine-tune (run G) ──────────────────────────────────────────────
FT = dict(name="G_finetune_triplet_aug", loss="triplet", augment=True, img_size=224, epochs=10,
          train_layers=["layer4"], lr=3e-4, backbone_lr_mult=0.3, warmup=1, weight_decay=1e-4,
          init_head_from="E_triplet_aug")
FT_BATCH_EVAL = 32

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()

print(f"torch threads: {torch.get_num_threads()} | DataLoader workers: {NUM_WORKERS}")
print("DATA_ROOT:", DATA_ROOT, "| OUTPUT_DIR:", OUTPUT_DIR.relative_to(config.PROJECT_ROOT))
""")

md(r"""
## 2. Week 2 inputs

Week 3 uses Week 2's crops, its fit/holdout split of the train animals, and its cached features. Val and test animals are never trained on.
""")

code(r"""
need = [WEEK2_DIR / "crops_manifest.csv", WEEK2_DIR / "cls_split.csv", WEEK2_DIR / "week2_selection.json"]
missing = [str(p.relative_to(config.PROJECT_ROOT)) for p in need if not p.exists()]
assert not missing, f"Run Week 2 first; missing: {missing}"
week2 = json.loads((WEEK2_DIR / "week2_selection.json").read_text())
PREPROCESS = week2["preprocess"]
LABEL_MAP = week2["label_map"]
assert week2["crop_size"] == CROP_SIZE
feat_path = Path(week2["feature_cache"][FEAT_NAME])
assert feat_path.exists(), f"Week 2 feature cache missing: {feat_path}"

crops_df = pd.read_csv(WEEK2_DIR / "crops_manifest.csv", dtype={"animal_id": str})
crops_df["file_key"] = crops_df["animal_id"] + "/" + crops_df["crop_path"].map(lambda p: Path(p).name)
assert all((DATA_ROOT / p).exists() for p in crops_df["crop_path"]), "crops missing: re-run Week 2 §3.4"
cls_split = pd.read_csv(WEEK2_DIR / "cls_split.csv", dtype={"animal_id": str})

from mpala.muzzle_dataset import MuzzleDataset, seed_worker
def keys_of(ds):
    return [f"{a}/{Path(p).name}" for p, a in ds.samples]

# Every list below is in MuzzleDataset order, so features, labels and images line up
files = {"fit": cls_split.loc[cls_split["cls_split"] == "fit", "file_key"].tolist(),
         "holdout": cls_split.loc[cls_split["cls_split"] == "holdout", "file_key"].tolist(),
         "val": crops_df.loc[crops_df["split"] == "val", "file_key"].tolist(),
         "test": crops_df.loc[crops_df["split"] == "test", "file_key"].tolist()}
KEYS = {s: keys_of(MuzzleDataset(CROPS_DIR, files=f)) for s, f in files.items()}
IDS = {s: np.array([k.split("/")[0] for k in v]) for s, v in KEYS.items()}
Y = {s: np.array([LABEL_MAP[a] for a in IDS[s]]) for s in ("fit", "holdout")}

assert set(IDS["fit"]) == set(IDS["holdout"]) == set(LABEL_MAP), "fit/holdout animals must be the training classes"
assert not set(KEYS["fit"]) & set(KEYS["holdout"]), "LEAK: image in both fit and holdout"
for s in ("val", "test"):
    assert not set(IDS[s]) & set(LABEL_MAP), f"LEAK: a {s} animal is a training class"
assert not set(IDS["val"]) & set(IDS["test"]), "LEAK: animal in both val and test"

z = np.load(feat_path)
fidx = {k: i for i, k in enumerate(z["keys"].tolist())}
FEATS = {s: z["feats"][[fidx[k] for k in KEYS[s]]].astype(np.float32) for s in KEYS}
TRAIN_COUNTS = np.bincount(Y["fit"], minlength=len(LABEL_MAP))
print(f"PASS  no leakage | {len(LABEL_MAP)} classes | fit images per class: min {TRAIN_COUNTS.min()}, "
      f"median {int(np.median(TRAIN_COUNTS))}, max {TRAIN_COUNTS.max()}")
display(pd.DataFrame({s: {"images": len(KEYS[s]), "animals": len(set(IDS[s])), "feature_dim": FEATS[s].shape[1]}
                      for s in KEYS}).T)
""")

md(r"""
### 2.1 Week 3 modules

- `mpala/muzzle_imbalance.py`: class weights and per-class metrics *(Lesala)*
- `mpala/muzzle_augment.py`: heavy augmentation *(Calvin)*
- `mpala/muzzle_metric.py`: triplet losses, P × K sampling, head training on cached features, the partial fine-tune, and the shared evaluation *(Calvin)*
- `mpala/muzzle_infer.py`: the FaceNet head and the backbone + head model. Week 4 loads checkpoints through it.
""")

code(r"""
import mpala.muzzle_imbalance as muzzle_imbalance, mpala.muzzle_augment as muzzle_augment, mpala.muzzle_metric as muzzle_metric
display(Code(filename=muzzle_imbalance.__file__, language="python"))
display(Code(filename=muzzle_augment.__file__, language="python"))
Code(filename=muzzle_metric.__file__, language="python")
""")

code(r"""
from mpala.muzzle_preprocess import build_transform, MuzzleEnhance, IMAGENET_MEAN, IMAGENET_STD
from mpala.muzzle_train import FeatureHead, backbone_only, extract_backbone_features, head_embed, reid_metrics
from mpala.muzzle_imbalance import class_weights
from mpala.muzzle_augment import build_train_transform, SaltPepperNoise, BlackoutMask
from mpala.muzzle_metric import (batch_hard_triplet_loss, semi_hard_triplet_loss, PKSampler, fit_feature_head,
                                 fit_partial_finetune, embed_loader, full_evaluation)
from mpala.muzzle_infer import EmbeddingHead, MuzzleModel
""")

md(r"""
## 3. Weighted Cross-Entropy *(Lesala — Student A)*

With plain cross-entropy every **image** counts equally, so the animals with the most photos dominate the gradient. Weighted cross-entropy (WCE) multiplies each image's loss by a weight for its class, $w_{y_i}$:

$$\mathcal{L}_{WCE} = -\frac{\sum_i w_{y_i}\,\log p_{i,y_i}}{\sum_i w_{y_i}}, \qquad
w_c = \frac{N}{C\cdot n_c}\ \text{(inverse frequency)}$$

- $N$ is the total number of fit images
- $C$ is the number of classes (animals)
- $n_c$ is the number of fit images of class $c$

With inverse-frequency weights, **every class contributes the same total weight** ($n_c\,w_c = N/C$), whatever its size. Two softer schemes are computed for comparison, inverse square root and the "effective number of samples" (Cui et al., 2019). `WCE_SCHEME` selects the one used for training.
""")

code(r"""
schemes = {s: class_weights(TRAIN_COUNTS, s).numpy() for s in ("none", "inverse_sqrt", "effective", "inverse")}
order = np.argsort(-TRAIN_COUNTS)

fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
ax = axes[0]
ax.bar(range(len(order)), TRAIN_COUNTS[order], color="#B0BEC5", width=1.0, label="images per animal (fit set)")
ax.set(xlabel="animal (sorted by size)", ylabel="# images", title="Class sizes and WCE weights")
ax2 = ax.twinx()
for s, c in zip(("inverse", "inverse_sqrt", "effective"), ("#C44E52", "#DD8452", "#4C72B0")):
    ax2.plot(range(len(order)), schemes[s][order], color=c, lw=2, label=f"w ({s})")
ax2.set_ylabel("class weight (mean = 1)")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center")
ax = axes[1]
for s, c in zip(("none", "inverse_sqrt", "effective", "inverse"), ("gray", "#DD8452", "#4C72B0", "#C44E52")):
    contrib = TRAIN_COUNTS * schemes[s]
    ax.plot(range(len(order)), (contrib / contrib.sum())[order] * 100, color=c, lw=2, label=s)
ax.set(xlabel="animal (sorted by size)", ylabel="% of total loss weight",
       title="Share of the loss each animal controls (inverse → flat line)")
ax.legend()
savefig("01_wce_weights")

idx = {"largest class": order[0], "median class": order[len(order) // 2], "smallest class": order[-1]}
tbl = pd.DataFrame({name: {"n_images": int(TRAIN_COUNTS[i]), **{f"w_{s}": round(float(w[i]), 3) for s, w in schemes.items()}}
                    for name, i in idx.items()}).T
WCE_WEIGHTS = class_weights(TRAIN_COUNTS, WCE_SCHEME)
pd.DataFrame({"animal_id": sorted(LABEL_MAP, key=LABEL_MAP.get), "n_fit_images": TRAIN_COUNTS,
              "weight": WCE_WEIGHTS.numpy()}).to_csv(OUTPUT_DIR / "wce_weights.csv", index=False)
print(f"Using WCE_SCHEME = '{WCE_SCHEME}' (weight vector saved to wce_weights.csv)")
tbl
""")

code(r"""
# Unit check: PyTorch's weighted mean is scale-invariant, and WCE shifts loss share towards small classes
logits = torch.zeros(len(TRAIN_COUNTS)).repeat(4, 1)
y = torch.tensor([order[0]] * 3 + [order[-1]])          # 3 images of the biggest animal, 1 of the smallest
w = WCE_WEIGHTS
l_wce = nn.CrossEntropyLoss(weight=w)(logits, y)
assert torch.isclose(nn.CrossEntropyLoss(weight=w * 7.3)(logits, y), l_wce), "weighted CE should be scale-invariant"
share_small = (w[order[-1]] / (3 * w[order[0]] + w[order[-1]])).item()
print(f"PASS  weighted CE is scale-invariant | with equal per-image losses, the smallest animal's share of this "
      f"batch's loss goes from 25% (CE) to {share_small:.0%} (WCE)")
""")

md(r"""
## 4. Heavy data augmentation *(Calvin Gacheru — Student B)*

Each augmentation mimics something that happens on a farm:

| Augmentation | Setting | Field condition it simulates |
|---|---|---|
| Horizontal flip | p = 0.5 | camera on the other side of the head. A mirrored muzzle print is a different pattern; the brief asks for this augmentation, so its effect is part of the ablation. |
| Rotation | ±15° | the animal tilting its head, or the camera not held level |
| Brightness / contrast / colour jitter | ±40 % / ±30 % / ±20 % | morning vs afternoon light, shade, overcast sky |
| Gaussian blur | σ 0.1–2.0, p = 0.3 | motion and missed focus |
| Salt-and-pepper noise | 0.5–3 % of pixels, p = 0.3 | sensor noise in low light, dust |
| Blackout masks | 1–3 squares of 10–25 % of the side, p = 0.5 | mud, feed or mucus on the muzzle, a handler's hand |

**Order:** resize → camera corruptions (geometry, light, blur, noise) → CLAHE + unsharp → blackout → tensor.
- Corruptions come before enhancement because in the field they happen in the camera, and deployment enhances whatever the camera produced.
- Blackout comes last so that occluders stay black.
""")

code(r"""
sample_key = KEYS["fit"][int(np.random.default_rng(SEED).integers(len(KEYS["fit"])))]
img = Image.open(CROPS_DIR / sample_key).convert("RGB").resize((CROP_SIZE, CROP_SIZE))
forced = {   # each augmentation forced on (p = 1) to show what it does
    "original": lambda im: im,
    "horizontal flip": lambda im: im.transpose(Image.FLIP_LEFT_RIGHT),
    "rotation +15°": lambda im: im.rotate(15, resample=Image.BILINEAR),
    "brightness −40%": lambda im: Image.fromarray((np.asarray(im) * 0.6).astype(np.uint8)),
    "Gaussian blur σ=2": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
    "salt & pepper 3%": SaltPepperNoise(amount=(0.03, 0.03)),
    "blackout": BlackoutMask(),
    "→ CLAHE + unsharp": MuzzleEnhance(**PREPROCESS),
}
random.seed(SEED); np.random.seed(SEED)
fig, axes = plt.subplots(1, len(forced), figsize=(2.6 * len(forced), 3))
for ax, (name, fn) in zip(axes, forced.items()):
    ax.imshow(fn(img)); ax.set_title(name, fontsize=9); ax.axis("off")
fig.suptitle("Individual augmentations (forced on)")
savefig("02_augmentations_individual")

tf = build_train_transform(CROP_SIZE, PREPROCESS, augment=True)
mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
fig, axes = plt.subplots(2, 8, figsize=(20, 5.4))
for ax in axes.ravel():
    ax.imshow((tf(img) * std + mean).clamp(0, 1).permute(1, 2, 0)); ax.axis("off")
fig.suptitle("16 random draws of the full training pipeline (augment → enhance → blackout), same source image")
savefig("03_augmentations_pipeline")
print(tf)
""")

md(r"""
### 4.1 Augmented feature copies (offline augmentation for runs C, D, E)

Each copy runs every fit image through the training pipeline above, with its own seed, and stores the frozen-ResNet50 features. Copies are cached one file at a time, so an interrupted run continues with the next copy.
""")

code(r"""
fit_ds_aug = MuzzleDataset(CROPS_DIR, files=files["fit"], transform=build_train_transform(CROP_SIZE, PREPROCESS, augment=True))
assert keys_of(fit_ds_aug) == KEYS["fit"]
backbone = None
aug_views = []
for v in range(N_AUG_VIEWS):
    path = FEAT_DIR / f"{FEAT_NAME}_fit_aug{v}.npz"
    if path.exists() and np.load(path)["keys"].tolist() == KEYS["fit"]:
        aug_views.append(np.load(path)["feats"].astype(np.float32))
        print(f"copy {v}: cached")
        continue
    if backbone is None:
        backbone = backbone_only(ARCH).to(memory_format=torch.channels_last)
    print(f"copy {v}: extracting {len(fit_ds_aug)} augmented images")
    torch.manual_seed(SEED + v); random.seed(SEED + v); np.random.seed(SEED + v)
    loader = DataLoader(fit_ds_aug, batch_size=32, shuffle=False, num_workers=NUM_WORKERS, worker_init_fn=seed_worker,
                        generator=torch.Generator().manual_seed(SEED + v))
    feats = extract_backbone_features(backbone, loader, DEVICE)
    np.savez(path.with_name(path.stem + ".tmp.npz"), feats=feats, keys=np.array(KEYS["fit"]))
    path.with_name(path.stem + ".tmp.npz").replace(path)
    aug_views.append(feats.astype(np.float32))
del backbone
VIEWS = {False: FEATS["fit"][None], True: np.stack(aug_views)}
drift = [float(np.mean(np.sum(a * FEATS["fit"], 1) / np.linalg.norm(a, axis=1) / np.linalg.norm(FEATS["fit"], axis=1)))
         for a in aug_views]
print(f"Augmented copies: {VIEWS[True].shape} | mean cosine similarity to the clean features per copy: "
      + ", ".join(f"{d:.3f}" for d in drift))
""")

md(r"""
## 5. Triplet Loss / FaceNet *(Calvin Gacheru — Student B)*

FaceNet learns an embedding $f(x)\in\mathbb{R}^{128}$ with $\lVert f(x)\rVert_2 = 1$, so that two photos of the same cow are close and photos of different cows are far apart:

$$\mathcal{L} = \sum \big[\, \lVert f(a)-f(p)\rVert_2 - \lVert f(a)-f(n)\rVert_2 + \alpha \,\big]_+ ,\qquad \alpha = 0.2$$

- $a$ is an **anchor** photo of a cow
- $p$ is a **positive**: another photo of the same cow
- $n$ is a **negative**: a photo of a different cow
- $\alpha$ is the **margin** by which the negative must be farther than the positive

**Head:** `Linear(2048→512) → BN → ReLU → Linear(512→128)` → L2-normalise (`muzzle_infer.EmbeddingHead`).

**Batches:** each batch holds **P = 16 animals × K = 4 images**, so every anchor has positives and negatives in the same batch.

**Mining**, i.e. which triplets to train on:
- `batch_hard` (used): for each anchor, the farthest positive and the closest negative in the batch
- `semi_hard`: the original FaceNet rule, the closest negative that is still *farther* than the positive

The model has no class head, so **it works for animals never seen in training**. To register a new cow, store its embedding; to recognise it later, find the nearest stored embedding. The val/test re-ID metrics measure exactly this.
""")

code(r"""
# Unit checks on the losses with hand-made embeddings
e = torch.nn.functional.normalize(torch.tensor([[1., 0.], [0.99, 0.1], [0., 1.], [0.1, 0.99]]), dim=1)
l_good, _ = batch_hard_triplet_loss(e, torch.tensor([0, 0, 1, 1]), MARGIN)
l_bad, _ = batch_hard_triplet_loss(e, torch.tensor([0, 1, 0, 1]), MARGIN)
assert l_good.item() == 0 and l_bad.item() > 0.5, (l_good, l_bad)
l_semi, _ = semi_hard_triplet_loss(e, torch.tensor([0, 1, 0, 1]), MARGIN)
print(f"PASS  well-separated clusters → loss {l_good:.3f}; mixed-up labels → batch-hard {l_bad:.3f}, semi-hard {l_semi:.3f}")
batch = next(iter(PKSampler(Y["fit"], *PK, seed=SEED)))
assert len(batch) == PK[0] * PK[1] and len(set(Y["fit"][batch])) == PK[0]
print(f"PASS  a P×K batch holds {PK[0]} animals × {PK[1]} images")
""")

md(r"""
## 6. Ablation runs A–F (heads on cached features)

All runs share:
- **Features:** frozen ImageNet ResNet50, 300 px crops, CLAHE + unsharp (Week 2's preprocessing)
- **Data:** the same fit/holdout split and the same val/test animals
- **Schedule:** 50 epochs, 3 warm-up epochs, then cosine decay
- **Best epoch:** chosen the same way for every run, by re-ID rank-1 on the val animals

| Run | Loss | Heavy augmentation | Optimiser |
|---|---|---|---|
| A | Cross-entropy (baseline, the same configuration as Week 2's `resnet50_enhanced_sgd`) | ✗ | SGD, LR 0.05 |
| B | Weighted cross-entropy | ✗ | SGD, LR 0.05 |
| C | Cross-entropy | ✓ | SGD, LR 0.05 |
| D | Weighted cross-entropy | ✓ | SGD, LR 0.05 |
| E | Triplet (FaceNet, 128-d) | ✓ | Adam, LR 1e-3 |
| F | Triplet (FaceNet, 128-d) | ✗ | Adam, LR 1e-3 |

A–D form a 2 × 2 factorial design, so the effect of WCE, of augmentation, and of combining them can be read off directly. E vs F isolates augmentation for the triplet model.
""")

code(r"""
def run_dir(name):
    return RUNS_DIR / name

all_metrics, all_reports, EMBS = {}, {}, {}
for run in RUNS:
    name, triplet = run["name"], run["loss"] == "triplet"
    cfg = {"arch": ARCH, "features": FEAT_NAME, "epochs": HEAD_EPOCHS, "warmup": 3, "weight_decay": 1e-4, "hidden": 512,
           "dropout": 0.3, "aug_views": N_AUG_VIEWS if run["augment"] else 0, "preprocess": PREPROCESS,
           **(TRI_OPT if triplet else CE_OPT), **run}
    print(f"\n══════ {name}: loss={run['loss']} | augment={run['augment']} ══════")
    torch.manual_seed(SEED)
    if triplet:
        cfg.update(embed_dim=EMBED_DIM, margin=MARGIN, mining=MINING, P=PK[0], K=PK[1])
        head = EmbeddingHead(FEATS["fit"].shape[1], EMBED_DIM)
        criterion = None
    else:
        head = FeatureHead(FEATS["fit"].shape[1], len(LABEL_MAP))
        if run["loss"] == "wce":
            cfg["wce_scheme"] = WCE_SCHEME
        criterion = nn.CrossEntropyLoss(weight=WCE_WEIGHTS if run["loss"] == "wce" else None)
    t0 = time.time()
    head, hist = fit_feature_head(head, VIEWS[run["augment"]], Y["fit"], (FEATS["holdout"], Y["holdout"]),
                                  (FEATS["val"], IDS["val"]), cfg, run_dir(name), criterion=criterion, seed=SEED)
    hist.to_csv(OUTPUT_DIR / "runs" / f"{name}_history.csv", index=False)
    emb = {s: head_embed(head, FEATS[s]) for s in ("fit", "holdout", "val", "test")}
    logits = None
    if not triplet:
        with torch.no_grad():
            head.eval(); logits = head(torch.as_tensor(FEATS["holdout"])).numpy()
    metrics, reports = full_evaluation(emb, Y["fit"], Y["holdout"], IDS["val"], IDS["test"], TRAIN_COUNTS, logits)
    best_epoch = torch.load(run_dir(name) / "best.pt", weights_only=False)["epoch"]
    all_metrics[name] = {"loss": run["loss"], "augment": run["augment"], "training": "head on frozen features (300 px)",
                         "best_epoch": best_epoch, "train_seconds": round(time.time() - t0, 1),
                         "checkpoint": str(run_dir(name) / "best.pt"), "kind": "head", "img_size": CROP_SIZE, **metrics}
    all_reports[name] = reports
    EMBS[name] = emb
    for kind, rep in reports.items():
        rep.to_csv(OUTPUT_DIR / "per_class" / f"{name}_{kind}.csv", index=False)
    print({k: round(v, 3) for k, v in metrics.items() if k in ("softmax_acc", "softmax_balanced_acc", "ncm_acc", "val_rank1", "test_rank1", "test_mAP")})
pd.DataFrame(all_metrics).T.to_csv(OUTPUT_DIR / "ablation_results_raw.csv")
""")

md(r"""
## 7. Run G: partial fine-tuning with triplet loss and heavy augmentation *(Calvin Gacheru — Student B)*

| Setting | Value |
|---|---|
| Model | ResNet50 (ImageNet) + FaceNet 128-d head (`muzzle_infer.MuzzleModel`) |
| Trainable | `layer4` (the last residual block, about 15 M of 23.5 M backbone parameters) and the head. `conv1`–`layer3` stay frozen, with BatchNorm statistics fixed. |
| Initialisation | The head starts from run E (the triplet head trained on augmented frozen features), so fine-tuning starts from a working embedding |
| Input | 224 × 224, resized from the 300 × 300 crop. This is about 2.5 × cheaper than 300 px on this CPU. |
| Augmentation | the full §4 pipeline, applied online (a new random draw every epoch) |
| Loss | batch-hard triplet, margin 0.2, P = 16 animals × K = 4 images |
| Optimiser | AdamW: head LR 3e-4, `layer4` LR 9e-5 (0.3 ×), 1 warm-up epoch, then cosine decay |
| Epochs | 10. Epoch 0 is the starting model, and the best epoch is chosen by val-animal rank-1. |

A checkpoint is written after every epoch, so an interrupted run resumes where it stopped.
""")

code(r"""
size = FT["img_size"]
eval_tf = build_transform(size, enhance=True, params=PREPROCESS)
ft_fit = MuzzleDataset(CROPS_DIR, files=files["fit"], transform=build_train_transform(size, PREPROCESS, augment=True),
                       label_map=LABEL_MAP)
assert keys_of(ft_fit) == KEYS["fit"]
ft_eval = {s: MuzzleDataset(CROPS_DIR, files=files[s], transform=eval_tf, label_map=LABEL_MAP) for s in KEYS}
ft_loaders = {
    "fit": DataLoader(ft_fit, batch_sampler=PKSampler(ft_fit.targets(), *PK, seed=SEED), num_workers=NUM_WORKERS,
                      worker_init_fn=seed_worker, persistent_workers=NUM_WORKERS > 0),
    "val": DataLoader(ft_eval["val"], batch_size=FT_BATCH_EVAL, shuffle=False, num_workers=NUM_WORKERS),
}
ft_cfg = {"arch": ARCH, "embed_dim": EMBED_DIM, "margin": MARGIN, "mining": MINING, "P": PK[0], "K": PK[1],
          "preprocess": PREPROCESS, "hidden": 512, **FT}

torch.manual_seed(SEED)
ft_model = MuzzleModel(backbone_only(ARCH), EmbeddingHead(FEATS["fit"].shape[1], EMBED_DIM))
init = torch.load(run_dir(FT["init_head_from"]) / "best.pt", weights_only=False)
ft_model.head.load_state_dict(init["model"])
ft_model = ft_model.to(memory_format=torch.channels_last)
n_train = sum(p.numel() for n, p in ft_model.backbone.named_parameters() if n.split(".")[0] in FT["train_layers"])
print(f"Trainable backbone parameters: {n_train / 1e6:.1f} M of {sum(p.numel() for p in ft_model.backbone.parameters()) / 1e6:.1f} M "
      f"| {len(ft_loaders['fit'])} P×K batches per epoch")

t0 = time.time()
ft_model, ft_hist = fit_partial_finetune(ft_model, ft_loaders, IDS["val"], ft_cfg, run_dir(FT["name"]), DEVICE)
ft_hist.to_csv(OUTPUT_DIR / "runs" / f"{FT['name']}_history.csv", index=False)
print(f"Fine-tune finished ({(time.time() - t0) / 60:.0f} min in this session)")
""")

code(r"""
# Evaluate run G on every split (embeddings cached, since this is the slowest step after training)
ft_best = torch.load(run_dir(FT["name"]) / "best.pt", weights_only=False)
emb_path = run_dir(FT["name"]) / f"embeddings_epoch{ft_best['epoch']}.npz"
if emb_path.exists():
    ft_emb = dict(np.load(emb_path))
else:
    ft_emb = {}
    for s in ("fit", "holdout", "val", "test"):
        print(f"  embedding {s} ({len(ft_eval[s])} images)")
        ft_emb[s] = embed_loader(ft_model, DataLoader(ft_eval[s], batch_size=FT_BATCH_EVAL, num_workers=NUM_WORKERS), DEVICE)
    np.savez(emb_path, **ft_emb)
metrics, reports = full_evaluation(ft_emb, Y["fit"], Y["holdout"], IDS["val"], IDS["test"], TRAIN_COUNTS)
all_metrics[FT["name"]] = {"loss": "triplet", "augment": True, "training": f"fine-tuned layer4 + head ({size} px)",
                           "best_epoch": ft_best["epoch"], "train_seconds": float(ft_hist["seconds"].sum()),
                           "checkpoint": str(run_dir(FT["name"]) / "best.pt"), "kind": "full", "img_size": size, **metrics}
all_reports[FT["name"]] = reports
EMBS[FT["name"]] = ft_emb
for kind, rep in reports.items():
    rep.to_csv(OUTPUT_DIR / "per_class" / f"{FT['name']}_{kind}.csv", index=False)
pd.DataFrame(all_metrics).T.to_csv(OUTPUT_DIR / "ablation_results_raw.csv")
print({k: round(v, 3) for k, v in metrics.items() if k in ("ncm_acc", "val_rank1", "test_rank1", "test_mAP")})
""")

md(r"""
## 8. Comparative ablation table *(deliverable)*

| Column | Images | What it measures |
|---|---|---|
| **Holdout accuracy** | held-out photos of the *training* cows | closed-set accuracy, i.e. classification |
| **Balanced accuracy** | same | the mean of the per-animal recalls, so every cow counts equally. This is the metric WCE targets. |
| **Smallest-25 % accuracy** | same, only the cows with the fewest photos | accuracy on minority classes |
| **NCM accuracy** | same | nearest class centroid on the embeddings: one method for every model, including those without a classifier |
| **Test rank-1 / rank-5 / mAP / one-shot** | photos of **cows never seen in training** | re-identification, i.e. the deployment task |

Holdout, balanced and smallest-25 % accuracy use the softmax head where there is one (A–D). The triplet models (E–G) have no classifier, so these columns use nearest-centroid matching on their embeddings. Δ columns are percentage points relative to run A.
""")

code(r"""
raw = pd.DataFrame(all_metrics).T
def pick(r, k):
    return r[f"softmax_{k}"] if pd.notna(r.get(f"softmax_{k}", np.nan)) else r[f"ncm_{k}"]
num = ["Holdout acc", "Balanced acc", "Smallest-25% acc", "NCM acc", "Val rank-1",
       "Test rank-1", "Test rank-5", "Test mAP", "Test one-shot"]
table = pd.DataFrame({
    "Loss": raw["loss"].str.upper().replace({"TRIPLET": "Triplet (128-d)"}),
    "Heavy aug": raw["augment"].map({True: "✓", False: "✗"}),
    "Training": raw["training"],
    "Holdout acc": [pick(r, "acc") for _, r in raw.iterrows()],
    "Balanced acc": [pick(r, "balanced_acc") for _, r in raw.iterrows()],
    "Smallest-25% acc": [pick(r, "minority_acc") for _, r in raw.iterrows()],
    "NCM acc": raw["ncm_acc"], "Val rank-1": raw["val_rank1"],
    "Test rank-1": raw["test_rank1"], "Test rank-5": raw["test_rank5"],
    "Test mAP": raw["test_mAP"], "Test one-shot": raw["test_one_shot_acc"],
}).astype({c: float for c in num})
base = table.loc["A_ce"]
for c in ["Holdout acc", "Balanced acc", "Smallest-25% acc", "Test rank-1", "Test mAP"]:
    table[f"Δ {c}"] = (table[c] - base[c]) * 100
table.to_csv(OUTPUT_DIR / "ablation_table.csv")

fmt = {c: "{:.1%}" for c in num} | {c: "{:+.1f} pp" for c in table.columns if c.startswith("Δ")}
md_table = table.copy()
for c, f in fmt.items():
    md_table[c] = md_table[c].map(f.format)
(OUTPUT_DIR / "ablation_table.md").write_text(md_table.to_markdown())
table.style.format(fmt).background_gradient(subset=["Balanced acc", "Test rank-1"], cmap="Greens")
""")

code(r"""
# 2 × 2 factorial view (runs A–D): effect of WCE (columns) and augmentation (rows)
fact = raw[raw["loss"].isin(["ce", "wce"])]
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, (metric, title) in zip(axes, [("softmax_balanced_acc", "Holdout balanced accuracy"),
                                      ("softmax_minority_acc", "Smallest-25% classes accuracy"),
                                      ("test_rank1", "Unseen test animals rank-1")]):
    grid = fact.pivot_table(index="augment", columns="loss", values=metric, aggfunc="first").astype(float)
    grid = grid.reindex(index=[False, True], columns=["ce", "wce"])
    ax.imshow(grid.values, cmap="Greens", vmin=grid.values.min() - 0.05, vmax=grid.values.max() + 0.02)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{grid.values[i, j]:.1%}", ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1], ["CE", "WCE"]); ax.set_yticks([0, 1], ["no aug", "heavy aug"]); ax.set_title(title)
fig.suptitle("Ablation: WCE × heavy augmentation (ResNet50 features)")
savefig("04_ablation_2x2")

metrics_plot = ["Holdout acc", "Balanced acc", "Smallest-25% acc", "Test rank-1", "Test mAP"]
ax = table[metrics_plot].plot.bar(figsize=(14, 4.5), width=0.8, rot=0)
ax.set(ylim=(0, 1.05), title="Ablation results by run", ylabel="score")
ax.legend(ncol=5, loc="upper center", fontsize=8)
savefig("05_ablation_bars")
""")

code(r"""
# Where does WCE help? Per-class holdout recall grouped by class size
rows = []
for name, reps in all_reports.items():
    rep = reps.get("softmax", reps["ncm"])
    rows.append(rep.groupby("size_quartile", observed=True)["recall"].mean().rename(name))
q = pd.DataFrame(rows).T
ax = q.plot.bar(figsize=(13, 4.2), rot=0, width=0.8)
ax.set(title="Holdout recall by class-size quartile (Q1 = animals with fewest photos)", ylabel="mean per-class recall", ylim=(0, 1.05))
ax.legend(fontsize=8, ncol=4)
savefig("06_recall_by_class_size")
q.round(3)
""")

code(r"""
# Training curves (val-animal rank-1 is the shared model-selection metric)
fig, axes = plt.subplots(1, 3, figsize=(18, 4.2))
for name in all_metrics:
    h = pd.read_csv(OUTPUT_DIR / "runs" / f"{name}_history.csv")
    axes[0].plot(h["epoch"], h["val_rank1"], label=name, marker="o" if name == FT["name"] else None, ms=3)
    if "holdout_acc" in h:
        axes[1].plot(h["epoch"], h["holdout_acc"], label=name)
    if "active_triplets" in h:
        axes[2].plot(h["epoch"], h["active_triplets"], label=name)
axes[0].set(title="Val-animal re-ID rank-1", xlabel="epoch", ylim=(0, 1.02))
axes[1].set(title="Holdout accuracy (classifiers)", xlabel="epoch", ylim=(0, 1.02))
axes[2].set(title="Triplets still violating the margin (batch-hard)", xlabel="epoch", ylim=(0, 1.02))
for a in axes:
    a.legend(fontsize=8)
savefig("07_training_curves_all")
""")

md("## 9. Select the models for Week 4 & save")

code(r"""
# Selection uses VAL animals only (never test), consistent with how epochs were chosen
best_name = raw["val_rank1"].astype(float).idxmax()
emb_name = raw[raw["loss"] == "triplet"]["val_rank1"].astype(float).idxmax()

def spec(name):
    r = raw.loc[name]
    s = {"run": name, "checkpoint": str(Path(r["checkpoint"]).relative_to(DATA_ROOT)), "kind": r["kind"],
         "type": "triplet" if r["loss"] == "triplet" else "classifier", "arch": ARCH, "img_size": int(r["img_size"]),
         "enhance": True, "val_rank1": float(r["val_rank1"])}
    if r["loss"] == "triplet":
        s["embed_dim"] = EMBED_DIM
    return s

selection = {"best_overall": spec(best_name), "embedding_128d": spec(emb_name), "arch": ARCH,
             "n_classes": len(LABEL_MAP), "label_map": LABEL_MAP, "preprocess": PREPROCESS, "crop_size": CROP_SIZE}
(OUTPUT_DIR / "selected_models.json").write_text(json.dumps(selection, indent=2))

# Check that Week 4 can load both models and reproduces this notebook's test rank-1
from mpala.muzzle_infer import load_model, resolve
for role in ("best_overall", "embedding_128d"):
    s = dict(selection[role], checkpoint=str(resolve(selection[role]["checkpoint"], DATA_ROOT)))
    m, sec = load_model(s)
    ds = MuzzleDataset(CROPS_DIR, files=files["test"], transform=build_transform(s["img_size"], enhance=True, params=PREPROCESS))
    e = embed_loader(m, DataLoader(ds, batch_size=32, num_workers=NUM_WORKERS))
    r1 = reid_metrics(e, IDS["test"])["rank1"]
    print(f"{role:15s} {s['run']:24s} ({s['kind']}) loads in {sec:.1f}s | test rank-1 from images {r1:.4f} "
          f"vs table {raw.loc[s['run'], 'test_rank1']:.4f}")
    assert abs(r1 - raw.loc[s["run"], "test_rank1"]) < 0.01, "Week 4 loading does not reproduce the Week 3 result"

print(f"\nBest on val animals: {best_name} | 128-d embedding model for Week 4: {emb_name}")
for p in sorted(OUTPUT_DIR.rglob("*")):
    if p.is_file():
        print(f"  {str(p.relative_to(OUTPUT_DIR)):45s} {p.stat().st_size / 1024:8.1f} KB")
""")

if FINDINGS.exists():
    md(FINDINGS.read_text())

md(r"""
### Week 3 checklist
- [ ] WCE: the weight-vector formula, figure `01_wce_weights.png` and `wce_weights.csv` *(Lesala — A)*
- [ ] Augmentation figures `02`, `03` and `mpala/muzzle_augment.py` *(Calvin — B)*
- [ ] Triplet / FaceNet: `mpala/muzzle_metric.py`, the loss unit checks, and the partial fine-tune (run G) *(Calvin — B)*
- [ ] **Ablation table** (`ablation_table.csv` / `.md`), the 2 × 2 figure (`04`) and recall by class size (`06`) *(both)*
- [ ] In the report, explain:
  - which technique helped *closed-set* accuracy, which helped *unseen-animal* re-ID, and why the two can disagree
  - whether horizontal flipping is appropriate, given that a mirrored muzzle print is a different pattern
  - the CPU constraint: frozen-feature heads with offline augmentation for A–F, and one partial fine-tune at 224 px for G

### Hand-off to Week 4
`outputs/week3/selected_models.json` names two models:
- `best_overall`, the highest val-animal rank-1, used for the latency benchmark
- `embedding_128d`, the best triplet model, used for the JPEG tests, t-SNE and the demo

Both load through `mpala.muzzle_infer.load_model`, and the cell above checks that they reproduce this notebook's test rank-1.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "mpala", "display_name": "Python 3.11 (mpala)", "language": "python"},
                  "language_info": {"name": "python", "version": "3.11"}}
out = ROOT / "Week3_Imbalance_Augmentation_Triplet.ipynb"
nbf.write(nb, out)
print("wrote", out)
