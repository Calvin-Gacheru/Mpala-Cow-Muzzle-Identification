# MPALA Code Documentation

Technical reference for the MPALA muzzle-identification codebase: how the repository is organised, how data flows through it, what each module provides, and how to reproduce every result.

| | |
|---|---|
| **Language / runtime** | Python 3.11, PyTorch (CPU build), Ultralytics YOLO, Streamlit |
| **Environment** | `uv` (`pyproject.toml`, `uv.lock`) |
| **Package** | `mpala` (installed in editable mode from `src/mpala/` by `uv sync`) |
| **Seed** | 42, everywhere |
| **Authors** | Lesala · Calvin Gacheru |

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Setup](#2-setup)
3. [Pipeline overview](#3-pipeline-overview)
4. [Running the project](#4-running-the-project)
5. [Data and output locations](#5-data-and-output-locations)
6. [Module reference](#6-module-reference)
7. [Model checkpoint contract](#7-model-checkpoint-contract)
8. [Demonstration app](#8-demonstration-app)
9. [Design decisions](#9-design-decisions)
10. [Conventions](#10-conventions)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Repository layout

```
Mpala-Cow-Muzzle-Identification/
├── src/mpala/                     reusable package, imported by every notebook and the app
│   ├── config.py                  paths, seed, worker count, .env loading
│   ├── ingest.py                  Roboflow download → one folder per animal
│   ├── split_by_animal.py         leakage-free 70/15/15 split + verification (CLI)
│   ├── muzzle_dataset.py          PyTorch Dataset / DataLoaders over per-animal folders
│   ├── muzzle_roi.py              YOLO detection and square cropping
│   ├── muzzle_preprocess.py       CLAHE + unsharp-mask enhancement transforms
│   ├── muzzle_train.py            backbones, heads, training loops, re-ID metrics, feature caching
│   ├── muzzle_imbalance.py        class weights for WCE, per-class metrics
│   ├── muzzle_augment.py          heavy field-condition augmentation
│   ├── muzzle_metric.py           triplet losses, P×K sampler, head / fine-tune training, evaluation
│   └── muzzle_infer.py            model loading, JPEG tests, latency timing, MuzzleIdentifier
├── scripts/
│   ├── build_week{1,2,3,4}.py     generate the weekly notebooks (source of truth for notebook text and code)
│   ├── week{2,3,4}_findings.md    verified findings, inserted into the notebooks by the builders
│   └── draw_split_diagram.py      report figure: split and evaluation protocol
├── Week1_Data_EDA_and_Split.ipynb
├── Week2_Preprocessing_YOLO_Baselines.ipynb
├── Week3_Imbalance_Augmentation_Triplet.ipynb
├── Week4_Robustness_Latency_Demo.ipynb
├── app/streamlit_app.py           register / identify web app
├── outputs/week{1..4}/            versioned results: CSVs, JSON, figures
├── report/                        final report (Markdown source, PDF, styles, build script)
├── docs/                          this document and the team-contribution record
├── pyproject.toml, uv.lock        pinned environment
└── .env.example                   template for the Roboflow API key
```

Large files (images, crops, cached features, checkpoints, about 5 GB) live outside the repository in `~/mpala_data/` (see §5).

## 2. Setup

```bash
git clone https://github.com/Calvin-Gacheru/Mpala-Cow-Muzzle-Identification
cd Mpala-Cow-Muzzle-Identification
uv sync                         # Python 3.11 env with CPU PyTorch; installs the mpala package
cp .env.example .env            # then set ROBOFLOW_API_KEY=<your key>
```

`uv sync` also registers the Jupyter kernel **"Python 3.11 (mpala)"** (kernel name `mpala`), used by VS Code and `uv run jupyter lab`.

The Roboflow key is read only from `.env` or the environment; it is never written to code or outputs. `.env` is git-ignored.

**Environment variables** (all optional except the key):

| Variable | Default | Purpose |
|---|---|---|
| `ROBOFLOW_API_KEY` | — | Download the dataset (Week 1, first run only) |
| `MPALA_DATA_ROOT` | `~/mpala_data` | Images, crops, cached features, checkpoints |
| `MPALA_OUTPUT_ROOT` | `<repo>/outputs` | Versioned CSVs, JSON and figures |

## 3. Pipeline overview

```
 Roboflow export (random image split, ignored)
        │  ingest.build_by_animal
        ▼
 by_animal/<animal_id>/*.jpg  +  labels_by_animal/<animal_id>/*.txt      ── Week 1
        │  split_by_animal.make_split   (70/15/15 by animal, MD5-verified)
        ▼
 split_manifest.csv ──► YOLO detector (train animals) ──► MuzzleCropper    ── Week 2
        │                                                    │ crop_square (300×300)
        ▼                                                    ▼
 crops_300/<animal_id>/*.jpg ──► MuzzleEnhance (CLAHE + unsharp) ──► ResNet50 / VGG16_BN
        │                                                    │
        │   cached frozen features ──► heads A–F (CE / WCE / triplet, ± aug)   ── Week 3
        │   images ──► run G: layer4 + 128-d head, triplet, online aug
        ▼
 selected_models.json ──► load_model ──► JPEG tests · latency · t-SNE · open-set ── Week 4
                                   └──► MuzzleIdentifier ──► Streamlit app
```

At inference time the full path is: **photo → YOLO box → square crop (300 px) → CLAHE + unsharp → embedding → cosine similarity to each registered cow's mean embedding → accept if ≥ threshold, else "unknown"**.

## 4. Running the project

Each week is a notebook generated from a builder script, then executed in place:

```bash
uv run python scripts/build_week1.py        # regenerate the notebook from its builder (optional)
uv run jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=mpala --ExecutePreprocessor.timeout=-1 \
    Week1_Data_EDA_and_Split.ipynb
```

Repeat for Weeks 2–4 in order; each notebook reads only the previous weeks' outputs and stops with a clear message if they are missing.

| Week | Notebook | Produces | CPU time |
|---|---|---|---|
| 1 | `Week1_Data_EDA_and_Split.ipynb` | per-animal folders, manifest, EDA, split | ≈ 4 min (+ one-time download) |
| 2 | `Week2_Preprocessing_YOLO_Baselines.ipynb` | YOLO detector, 300 px crops, enhancement, feature caches, baselines | several hours |
| 3 | `Week3_Imbalance_Augmentation_Triplet.ipynb` | ablation runs A–G, `selected_models.json` | ≈ 5 h (3.8 h fine-tune) |
| 4 | `Week4_Robustness_Latency_Demo.ipynb` | JPEG, latency, t-SNE, open-set, demo | ≈ 1.5 h |

Every long step is **resumable**: YOLO training, cropping, feature extraction and the fine-tune skip finished work and continue from their last checkpoint.

**Rebuilding a notebook discards its outputs.** Edit `scripts/build_weekN.py`, rebuild, and re-execute; do not hand-edit generated notebooks.

Other entry points:

```bash
uv run python -m mpala.split_by_animal --manifest outputs/week1/manifest_kept.csv --out-dir /tmp/split
uv run python scripts/draw_split_diagram.py
uv run streamlit run app/streamlit_app.py
report/build_report.sh                       # Markdown → PDF (needs pandoc + Chrome)
```

## 5. Data and output locations

**`~/mpala_data/`** (not versioned; kept outside OneDrive because of its size)

| Path | Contents |
|---|---|
| `roboflow_export/` | raw Roboflow export (YOLO format) |
| `by_animal/<id>/`, `labels_by_animal/<id>/` | images and YOLO labels, one folder per animal (hard links) |
| `crops_300/<id>/` | 300 × 300 muzzle crops |
| `week2/yolo_runs/muzzle/weights/best.pt` | trained detector |
| `week2/features/*.npz` | cached frozen-backbone features (`feats`, `keys`) |
| `week2/runs/`, `week3/runs/<run>/` | head and fine-tune checkpoints (`best.pt`, `last.pt`) |
| `week3/features/` | cached features of the augmented views |
| `week4/embeddings/` | cached embeddings for the JPEG tiers |
| `app_registry/<id>/` | Streamlit app's registered cows (`emb.npy`, thumbnails) |

**`outputs/`** (versioned)

| Path | Key files |
|---|---|
| `week1/` | `manifest_full.csv`, `manifest_kept.csv`, `animal_metadata.csv`, `capture_sessions.csv`, `splits/split_manifest.csv`, `splits/verification_report.txt`, `figures/` |
| `week2/` | `crops_manifest.csv`, `cls_split.csv`, `roi_quality.csv`, `yolo/test_metrics.json`, `preprocess_config.json`, `preprocessing_metrics.csv`, `baseline_results.csv`, `imagenet_feature_reid.csv`, `week2_selection.json`, `figures/` |
| `week3/` | `ablation_table.csv/.md`, `ablation_results_raw.csv`, `wce_weights.csv`, `per_class/`, `runs/*_history.csv`, `selected_models.json`, `figures/` |
| `week4/` | `jpeg_robustness.csv`, `latency_*.csv`, `tsne_separation.csv`, `open_set_test.csv`, `demo_queries.csv`, `headline_results.csv`, `week4_summary.json`, `figures/` |

## 6. Module reference

All modules live in `src/mpala/` and are imported as `from mpala.<module> import ...`. Transforms take and return PIL images unless stated otherwise.

### 6.1 `config`
Project-wide settings, loaded from the environment and `.env`.

| Name | Description |
|---|---|
| `PROJECT_ROOT`, `DATA_ROOT`, `OUTPUT_ROOT` | Resolved paths (see §2) |
| `ROBOFLOW_WORKSPACE`, `ROBOFLOW_PROJECT`, `ROBOFLOW_VERSION` | Dataset coordinates (`mpala-cow-muzzle-dataset` / `muzzle-annotation-0fzpo` / v2) |
| `SEED = 42`, `IMG_EXTS`, `NUM_WORKERS` | Global seed, accepted image extensions, DataLoader workers (≤ 4) |
| `week_dir(week)` | `outputs/week<N>/`, created on demand |
| `roboflow_api_key()` | Reads `ROBOFLOW_API_KEY`; raises a clear error if missing |
| `seed_everything(seed)` | Seeds `random`, NumPy and PyTorch |

### 6.2 `ingest`
Rebuilds the Roboflow export as one folder per animal, ignoring Roboflow's random image split.

| Name | Description |
|---|---|
| `download_export(export_dir, version, ...)` | Downloads the export once; reuses it if present |
| `fetch_tags(project, cache_path, refresh)` | Per-image Roboflow tags → DataFrame (cached) |
| `build_by_animal(export_dir, tags_df, by_animal_dir, labels_dir, id_corrections=None)` | Pools all images, resolves `animal_id` (tag, else filename), applies ID corrections, writes `by_animal/` and `labels_by_animal/` |
| `animal_id_from_filename(stem)` | Parses `cattle_<id>_<n>` |
| `timestamp_from_filename(stem)` | Capture time from camera filenames, when encoded |
| `parse_yolo_label(path)` | Reads YOLO boxes |

### 6.3 `split_by_animal`
Leakage-free split grouped by `animal_id`. Also a CLI (`python -m mpala.split_by_animal --help`).

| Name | Description |
|---|---|
| `split_animals(counts, fracs=(0.70, 0.15, 0.15), seed=42)` | Shuffles animals with the seed, then greedily assigns each to the split furthest below its target image share |
| `verify_split(df, n_expected)` | Asserts no shared IDs, no shared MD5s, no shared files and nothing dropped; returns the PASS report lines |
| `make_split(manifest, fracs, seed, min_images, out_dir)` | Filters animals with too few images, splits, verifies, writes `split_manifest.csv` and `verification_report.txt` |
| `summarize(df)` | Animals, images and shares per split |

### 6.4 `muzzle_dataset`

| Name | Description |
|---|---|
| `MuzzleDataset(root, animal_ids=None, files=None, transform=None, label_map=None, return_meta=False)` | Iterates `root/<animal_id>/*`; unknown animals get label −1. `from_split(...)`, `class_counts()`, `targets()` |
| `default_transform(size=300)` | Resize + ImageNet normalisation |
| `make_dataloaders(root, split_csv, batch_size, img_size, num_workers, seed, ...)` | Train/val/test loaders with seeded shuffling |
| `seed_worker(worker_id)` | Reproducible per-worker seeding |

### 6.5 `muzzle_roi`

| Name | Description |
|---|---|
| `load_rgb(path)` | Opens an image with EXIF orientation applied |
| `MuzzleCropper(weights, conf=0.25, imgsz=320, size=300, pad=0.10, device="cpu")` | `detect(images)` → `[(xyxy or None, confidence)]` (highest-confidence box); `__call__(img)` → `(crop or None, box, conf)` |
| `square_box(xyxy, w, h, pad)`, `crop_square(img, xyxy, size, pad)` | Pads, squares and clips a box; crops from the full-resolution photo with Lanczos resampling |
| `center_box(w, h, frac=0.6)` | Fallback box when nothing is detected |
| `yolo_to_xyxy(...)`, `box_iou(a, b)` | Box conversion and IoU |
| `pretrained_yolo(name)`, `downscaled_copy(src, dst, max_side)` | COCO weights download; small copies for fast detector training |

### 6.6 `muzzle_preprocess`

| Name | Description |
|---|---|
| `CLAHE(clip_limit=2.0, tile_grid=8)` | CLAHE on the L channel of LAB |
| `UnsharpMask(sigma=1.5, amount=1.0, threshold=0)` | Ridge/bead sharpening (the project uses threshold 2) |
| `MuzzleEnhance(**params)` | CLAHE followed by unsharp mask |
| `build_transform(size=300, enhance=True, params=None, augment=None, normalize=True)` | Resize → [enhance] → [augment] → tensor → [normalise]; used everywhere a model sees an image |
| `sharpness(img)`, `rms_contrast(img)` | Laplacian-variance sharpness and RMS contrast metrics |

### 6.7 `muzzle_train`

| Name | Description |
|---|---|
| `MuzzleNet(arch="resnet50", n_classes, pretrained=True, hidden=512, dropout=0.3)` | Backbone + head `Linear → BN → ReLU → Dropout(0.3) → Linear`; `embed()`, `set_backbone_trainable()` |
| `FeatureHead(feat_dim, n_classes, hidden=512, dropout=0.3)` | The same head, applied to cached features |
| `backbone_only(arch)`, `extract_backbone_features(...)`, `cached_features(arch, dataset, cache_path, ...)` | Frozen ImageNet backbones and on-disk feature caching (`feats`, `keys`) |
| `fit_head(data, cfg, out_dir, criterion, ...)` | Trains a head on cached features with warm-up, LR schedule, best-epoch checkpointing by val rank-1 |
| `fit(model, loaders, cfg, ckpt_dir, device, ...)` | Image-level training loop with frozen warm-up, AMP and resume |
| `make_optimizer(model, name, lr, weight_decay, backbone_lr_mult)`, `make_scheduler(opt, name, epochs, warmup)` | SGD/Adam; cosine or plateau schedules |
| `reid_metrics(emb, ids, one_shot_trials=10)` | Rank-1, rank-5, mAP, one-shot accuracy on L2-normalised embeddings |
| `evaluate`, `extract_embeddings`, `head_scores`, `head_embed` | Evaluation helpers |

### 6.8 `muzzle_imbalance`

| Name | Description |
|---|---|
| `class_weights(counts, scheme="inverse", beta=0.999)` | Weight vector normalised to mean 1. Schemes: `inverse` (N / (C·n_c)), `inverse_sqrt`, `effective` (Cui et al. 2019), `none` |
| `counts_in_label_order(dataset)` | Class counts ordered by label index |
| `per_class_report(y_true, y_pred, train_counts)`, `imbalance_metrics(...)` | Per-class recall, balanced accuracy, smallest-25 % accuracy |

### 6.9 `muzzle_augment`

| Name | Description |
|---|---|
| `SaltPepperNoise(amount=(0.005, 0.03), salt_ratio=0.5)`, `BlackoutMask(n=(1, 3), size=(0.10, 0.25))` | Sensor-noise and occlusion (1–3 black rectangles covering 10–25 % of the side) transforms |
| `augmentation_steps(p_blur=0.3, p_noise=0.3)` | Rotation ±15°, horizontal flip, brightness/contrast jitter, Gaussian blur, salt-and-pepper |
| `build_train_transform(size=300, enhance_params=None, augment=True, p_blackout=0.5, normalize=True)` | Resize → corruptions → CLAHE + unsharp → blackout → tensor |

### 6.10 `muzzle_metric`

| Name | Description |
|---|---|
| `batch_hard_triplet_loss(emb, labels, margin=0.2)` | FaceNet loss with batch-hard mining (Hermans et al. 2017); returns `(loss, fraction of active triplets)` |
| `semi_hard_triplet_loss(emb, labels, margin=0.2)` | Semi-hard variant |
| `PKSampler(labels, p=16, k=4, n_batches=None, seed=0)` | Batches of P animals × K images |
| `fit_feature_head(head, fit_views, y_fit, holdout, val, cfg, out_dir, criterion, seed)` | Trains CE/WCE/triplet heads on cached features; `fit_views` has shape (V, N, D) for V augmented copies |
| `fit_partial_finetune(model, loaders, val_ids, cfg, ckpt_dir, device)` | Fine-tunes the listed backbone layers + head; checkpoints every epoch, resumes from `last.pt`, keeps the best val rank-1 |
| `set_trainable`, `train_mode`, `embed_loader`, `nearest_centroid` | Helpers |
| `full_evaluation(emb, y_fit, y_hold, val_ids, test_ids, train_counts, logits_hold=None)` | All Week 3 table columns from embedding arrays |

### 6.11 `muzzle_infer`

| Name | Description |
|---|---|
| `EmbeddingHead(feat_dim, dim=128, hidden=512)` | FaceNet projection head, L2-normalised output |
| `MuzzleModel(backbone, head)` | `forward(x)` → `(embedding, logits or None)`; `embed(x)` |
| `load_model(spec, device="cpu", backbone=None)` | Builds a model from a `selected_models.json` entry → `(model, load_seconds)` (see §7) |
| `jpeg_roundtrip(img, quality)`, `psnr(a, b)`, `JpegCrops` | JPEG re-encoding and quality metrics |
| `run_models(models, loader, device)` | Runs several models, sharing backbone passes |
| `cross_reid(emb_q, emb_g, ids)` | Queries at one quality against a gallery at another |
| `templates`, `enrolment_scores(emb, ids, n_enroll=3)`, `eer_threshold(genuine, impostor)`, `open_set_rates(scores, threshold)` | Open-set evaluation |
| `time_ms(fn, device, warmup=10, iters=50)` | Latency with warm-up and CUDA synchronisation |
| `MuzzleIdentifier(cropper, model, transform, device="cpu", threshold=None)` | `register(id, images)`, `unregister(id)`, `identify(image, top_k=3)` → dict with `animal_id` (or `"unknown"`), `similarity`, `accepted`, `top_k`, `crop`, `box`, `conf` |

**Example: identify a photo**

```python
import json
from mpala.config import DATA_ROOT, OUTPUT_ROOT
from mpala.muzzle_infer import MuzzleIdentifier, load_model, resolve
from mpala.muzzle_preprocess import build_transform
from mpala.muzzle_roi import MuzzleCropper, load_rgb

sel = json.loads((OUTPUT_ROOT / "week3/selected_models.json").read_text())
w2  = json.loads((OUTPUT_ROOT / "week2/week2_selection.json").read_text())
spec = dict(sel["embedding_128d"], checkpoint=str(resolve(sel["embedding_128d"]["checkpoint"], DATA_ROOT)))

model, _ = load_model(spec)
ident = MuzzleIdentifier(
    MuzzleCropper(w2["yolo_weights"], imgsz=w2["yolo_imgsz"]),
    model,
    build_transform(spec["img_size"], enhance=spec["enhance"], params=sel["preprocess"]),
    threshold=0.886,                      # Week 4 equal-error-rate threshold
)
ident.register("L32", [load_rgb(p) for p in ["a.jpg", "b.jpg", "c.jpg"]])
print(ident.identify(load_rgb("query.jpg"))["animal_id"])
```

## 7. Model checkpoint contract

Week 3 writes `outputs/week3/selected_models.json`; Week 4 and the app read it.

```json
{
  "best_overall":   {"run": "C_ce_aug", "checkpoint": "week3/runs/C_ce_aug/best.pt",
                     "kind": "head", "type": "classifier", "arch": "resnet50",
                     "img_size": 300, "enhance": true, "val_rank1": 0.880},
  "embedding_128d": {"run": "G_finetune_triplet_aug", "checkpoint": "week3/runs/G_finetune_triplet_aug/best.pt",
                     "kind": "full", "type": "triplet", "arch": "resnet50",
                     "img_size": 224, "enhance": true, "val_rank1": 0.849, "embed_dim": 128},
  "label_map": {"001": 0, "...": "..."}, "preprocess": {"clip_limit": 2.0, "...": "..."}, "crop_size": 300
}
```

- `checkpoint` is absolute or relative to `DATA_ROOT`.
- `kind = "head"`: the file holds a head trained on cached features of the frozen ImageNet backbone; `load_model` attaches a fresh pretrained backbone.
- `kind = "full"`: the file holds the state dict of a fine-tuned `MuzzleModel(backbone, head)`.
- Each checkpoint file is `{"model", "feat_dim", "cfg", "epoch"}` plus `n_classes` (→ `FeatureHead`) or `embed_dim` (→ `EmbeddingHead`).
- Week 3 asserts that loading through `load_model` reproduces its own test rank-1.

## 8. Demonstration app

```bash
uv run streamlit run app/streamlit_app.py
```

| Tab | Function |
|---|---|
| **Identify** | Upload a muzzle photo → detected box, matching crop, verdict, top-5 registered cows with similarities; add the photo to a cow to correct a wrong answer |
| **Register a cow** | ID + several photos → stored embeddings |
| **Herd** | Browse and delete registered cows; bulk-load dataset cows (train / val / test / all) from their existing crops |

The register persists in `~/mpala_data/app_registry/`. The threshold defaults to the value in `outputs/week4/week4_summary.json` and can be changed in the sidebar.

## 9. Design decisions

| Decision | Rationale |
|---|---|
| Split strictly by `animal_id` (70/15/15); Roboflow's split discarded | Roboflow's random split puts 93 % of animals in more than one split |
| Two evaluation tracks: closed-set on train animals, re-ID on val/test animals | A softmax classifier cannot name unseen animals; re-ID is the deployment task |
| Choose models, epochs and thresholds on validation animals only | Test animals are reported once, free of tuning bias |
| Detect → crop → enhance | YOLO sees raw pixels; enhancement never amplifies background |
| No rotation alignment | No nostril landmarks; ±15° rotation augmentation instead |
| Augmentation order: resize → corruptions → enhance → blackout → tensor | Corruptions happen in the camera, before deployment's enhancement; occluders stay black |
| Heads on cached frozen features + one partial fine-tune | CPU-only compute (§6.1 of the report) |
| MD5 verification between weeks; seed 42 | Byte-identical data and reproducible runs |

## 10. Conventions

- **Notebooks are generated.** Change `scripts/build_weekN.py`, never the `.ipynb` directly.
- **Notebooks stand alone.** Each reads only earlier weeks' outputs and asserts with a clear message if one is missing.
- **Reusable code goes in `src/mpala/`**, not in notebook cells.
- **Findings are data-backed.** `scripts/weekN_findings.md` is written only after a verified run and states only what the outputs show.
- **No secrets in code.** The API key comes from `.env`.
- **Small, versioned outputs** go to `outputs/`; large artefacts go to `DATA_ROOT`.

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `ROBOFLOW_API_KEY is not set` | Copy `.env.example` to `.env` and set the key |
| A notebook stops with "missing … re-run Week N" | Run the earlier week first; outputs are read from `outputs/` and `DATA_ROOT` |
| `images missing or changed since Week 1` | The image files differ from the Week 1 manifest; re-run Week 1 |
| Kernel "mpala" not found | `uv sync`, then select "Python 3.11 (mpala)" |
| Latency numbers look inconsistent | Close other kernels and apps; time on an idle machine |
| Streamlit says no cows are registered | Use **Herd → Load these cows**, or register cows manually |
