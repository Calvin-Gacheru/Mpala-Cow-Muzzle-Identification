# MPALA — Muzzle Pattern Analysis & Livestock Authentication

Term project for **DSA4050A Deep Learning for Computer Vision** (USIU-Africa, lecturer Dr. Edward Ombui).
Pair project (Student A / Student B), four weeks, **due Week 13**.
Team: **Lesala** and **Calvin Gacheru**. The brief splits the work into Student A / Student B roles, but both worked together on this one machine,
so the notebooks carry **no A/B labels or per-section owners** (decided 2026-11-30). The brief's role table below is kept only as a reference.
Repo: https://github.com/Calvin-Gacheru/Mpala-Cow-Muzzle-Identification (**public**, branch `main`). The course PDFs are git-ignored.

Goal: identify individual cattle from close-up photos of the muzzle. Its bead-and-ridge pattern is unique and permanent, like a
fingerprint, which makes it a non-invasive alternative to ear tags and branding.

## Files in this folder
| File | What it is |
|---|---|
| `MPALA Project.pdf` | The official brief: objectives, weekly roadmap, A/B task split, grading rubric |
| `Muzzle Dataset Preprocessing Steps.pdf` | The lecturer's 6-step dataset preparation guide |
| `(DSA4050_FS26)_Roboflow_Setup_and_Validation.ipynb` | Provided boilerplate that checks the Roboflow API key, workspace, project, tag search and inference client |
| `Week1_Data_EDA_and_Split.ipynb` | Week 1: ingestion, manifest, quality filtering, EDA, animal-level split, PyTorch Dataset |
| `Week2_Preprocessing_YOLO_Baselines.ipynb` | Week 2: YOLO ROI detection and cropping, CLAHE + unsharp, ResNet50 / VGG16_BN baselines |
| `Week3_Imbalance_Augmentation_Triplet.ipynb` | Week 3 (ported, built by `scripts/build_week3.py`, not yet run): WCE, heavy augmentation, Triplet/FaceNet 128-d, partial fine-tune, ablation table |
| `Week4_Robustness_Latency_Demo.ipynb` | Week 4 (built by `scripts/build_week4.py`, not yet run): JPEG robustness, CPU/GPU latency, t-SNE, register/identify demo |

## Requirements from the brief

### Objectives
1. **Field protocol:** close-up, high-resolution RGB muzzle photos from a smartphone or telephoto lens.
2. **Split hygiene:** partition strictly by `animal_id`, with zero leakage across splits.
3. **Preprocessing and detection:** CLAHE plus unsharp-mask sharpening, then YOLO to crop the muzzle ROI.
4. **Class imbalance and embeddings:** Weighted Cross-Entropy, heavy augmentation, and/or Triplet Loss (FaceNet) giving 128-d embeddings.
5. **Models:** transfer learning from ImageNet backbones (VGG16_BN, ResNet50, Wide ResNet50).
6. **Robustness:** JPEG quality at 100 / 50 / 25 %, and inference latency in ms/image on CPU vs GPU.

### Roadmap and division of work
| Week | Student A | Student B | Deliverable |
|---|---|---|---|
| 1 | Field protocol documentation; metadata parsing (`animal_id`, breed, age) | PyTorch loader; 70/30 train/test split by `animal_id` | EDA notebook (images per animal, resolution distribution) + splitter script with zero ID overlap |
| 2 | CLAHE + unsharp-mask pipeline | YOLO (v5/v7) muzzle ROI, resize to 300×300, ResNet50 fine-tuning | Modular preprocessing module, ROI crop samples, loss/accuracy curves over 30–50 epochs |
| 3 | WCE loss + weight-vector calculation | Augmentation (±15° rotation, horizontal flip, brightness jitter, Gaussian blur, blackout masks, salt-and-pepper noise) + Triplet/FaceNet | Ablation table: accuracy before vs after WCE and augmentation |
| 4 | Lossy JPEG experiments (100/50/25 %, Pillow/DCT) | CPU vs GPU latency (ms/image, model load time) + t-SNE of 128-d embeddings | Final report + live demo notebook |

Week 2 also requires VGG16_BN and ResNet50 baselines trained with SGD or Adam and learning-rate decay.

### Grading rubric (100 pts)
| Points | Item |
|---|---|
| 10 | Field image capture |
| 15 | Partitioning and split hygiene: verified zero leakage by `animal_id`, reproducible DataLoaders |
| 20 | CLAHE/sharpening and automated YOLO ROI extraction |
| 25 | VGG16_BN / ResNet50 fine-tuning combined with WCE, augmentation or Triplet Loss |
| 15 | Robustness: JPEG tiers, CPU/GPU latency, t-SNE cluster separation |
| 15 | Report quality, code documentation, documented A/B task division |

### From the preprocessing guide
- Remove blurry, incomplete, over-exposed and feed-covered images, and remove animals with **≤ 3 images**.
- Optionally flag dirt, mucus and mud as a separate noise category.
- Annotate muzzle boxes in Roboflow or LabelImg, export in YOLO format, align horizontally, and resize to 300×300.
- The suggested split is **70 / 15 / 15** (train / val / test). The brief says 70/30; the project uses 70/15/15.

## Design decisions (keep these consistent)
- **Split protocol.** Splitting by animal means val and test cows are never seen in training, so a softmax classifier cannot name them.
  The project therefore measures two things separately:
  - *Closed-set classification:* inside the **train animals only**, each animal's images are split 80/20 at image level into
    `fit` and `holdout` (`week2/cls_split.csv`). This gives the holdout accuracy and the loss curves.
  - *Re-identification (the real deployment task):* val and test animals are matched by nearest neighbour on L2-normalised embeddings
    (rank-1, rank-5, mAP, one-shot accuracy). Val animals choose the epoch and model, and test animals are reported once.
- **Pipeline order is detect → crop → enhance.** YOLO runs on raw images. CLAHE and unsharp masking run on the 300×300 crop.
- **YOLO follows the same animal split.** It trains on train animals, picks its epoch on val, and reports mAP on test.
- **Crops are not rotated to a common angle.** There are no nostril landmarks to align to, so ±15° rotation augmentation covers tilt.
- **Augmentation order:** resize → camera corruptions (geometry, light, blur, noise) → CLAHE + unsharp → blackout → tensor.
- **Horizontal flip** is in the brief, but a mirrored muzzle print is a different pattern. Discuss its effect in the report.
- **Ignore Roboflow's train/valid/test split.** It is random by image and leaks animals across splits. The data is pooled and re-split by `animal_id`.
- `animal_id` comes from the Roboflow image **tag** (e.g. `L32`, any tag other than `Cow`/`Cattle`), with the filename
  `cattle_<animal_id>_<n>.jpg` as a fallback.
- Seed is **42** everywhere. Images are MD5-verified between weeks so every week uses byte-identical data.

## Week 1 results (local run; this supersedes the Colab run)
- Roboflow version 2 has 4,994 images of 244 animals. Each image has exactly one ID tag; the project holds 5,466 images in total.
- **The Colab run silently lost 313 HEIC uploads** (it restored the `.heic` extension, which the image filter skipped). The local version keeps the real `.jpg` extension, so they are retained.
- Tag `0656` is a typo for `066` (confirmed by the 33 `cattle_066_<n>` filenames). It is corrected via `ID_CORRECTIONS` and logged as `tag_corrected`.
  `MM105` (7 Nov evening) and `M105` (9 Nov morning) are kept separate because nothing shows they are the same cow; this needs checking with the field team.
- **Kept: 4,986 images of 242 animals.** `L11` and `M6` (3 images each) are dropped. One photo filed under both `073` and `074` is removed.
- Images per animal: 4–63, median 17, imbalance ratio 15.8, 29 animals with fewer than 10 images.
- **Split (animals / images): train 169 / 3,477, val 34 / 747, test 39 / 762.** All leakage checks pass, and the CLI reproduces the split.
- 556 images (11 %, 152 animals) have no muzzle box. The median box covers 21 % of the frame. The smallest image side is 780 px.
- Capture time (from filenames only; Roboflow strips EXIF) is known for 858 images: 7 Nov 09:01–09:08 and 17:30–18:49, and 9 Nov 07:26–08:48.
- Breed, sex and age are not recorded anywhere. A register at `outputs/week1/field_metadata.csv` is merged in automatically if one is added.

## Environment and data layout
- **Now runs locally on CPU** (Colab compute ran out). The machine has 4 physical / 8 logical cores, about 15 GB RAM, and no NVIDIA GPU.
- The environment is managed by **uv** with **Python 3.11** (`.python-version`, `pyproject.toml`, `uv.lock`). PyTorch comes from the CPU-only wheel index.
  - Set up with `uv sync`.
  - The Jupyter kernel is registered as **"Python 3.11 (mpala)"**. Or run `uv run jupyter lab`.
  - The Roboflow key goes in `.env` as `ROBOFLOW_API_KEY` (copy from `.env.example`; `.env` is git-ignored).
- **Local layout:**
  - Images live in `~/mpala_data/` (`roboflow_export/`, `by_animal/`, `labels_by_animal/`; hard-linked, about 5 GB). This is outside OneDrive because the onedrive client syncs the project folder.
  - Versioned outputs go to `outputs/weekN/` (CSVs, figures, splits).
  - Reusable code is in the installable package `src/mpala/`: `config` (paths, seed, `NUM_WORKERS`, `.env`), `ingest`, `split_by_animal` (CLI: `python -m mpala.split_by_animal`), `muzzle_dataset`.
- **Notebooks are generated** by `scripts/build_weekN.py`. Edit the builder, then run `uv run python scripts/build_weekN.py` and
  `uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=mpala <nb>`. Week 1 runs in about 3.5 minutes on CPU.
- Status: **All four weeks have run locally (finished 2026-11-30).** Findings for Weeks 2–4 are in `scripts/weekN_findings.md` and inside each notebook. The Streamlit app is `app/streamlit_app.py`.
- **Local Week 3 design:** runs A–F (CE / WCE / CE+aug / WCE+aug / triplet+aug / triplet) are heads on Week 2's cached `resnet50_enhanced` features.
  Augmentation is *offline*: `N_AUG_VIEWS=4` augmented copies of every fit image get frozen-backbone features (cached in `~/mpala_data/week3/features/`), and each epoch samples one copy per image.
  Run G is the partial fine-tune: `MuzzleModel(resnet50, EmbeddingHead)`, `layer4` + head, 224 px, online heavy aug, triplet loss, 10 epochs, head warm-started from E, resumable from `last.pt`.
  Week 3 asserts that the Week 4 loader reproduces its test rank-1.
- Notebook markdown must contain no placeholders; state only facts the data supports.
- **Colab state when compute ran out:** only Week 1 finished (its outputs are on Drive at `MyDrive/MPALA/week1/`). Week 2 onward has never run, so YOLO training, cropping and all model training happen locally.
- **Measured CPU speed (4 threads, batch 16):**

  | Model | Training | Inference |
  |---|---|---|
  | ResNet50 at 300 px | 1,340 ms/img, about 58 min/epoch | 300 ms/img |
  | ResNet50 at 224 px | 536 ms/img, about 23 min/epoch | 152 ms/img |
  | ResNet18 at 224 px | 185 ms/img, about 8 min/epoch | 60 ms/img |

- **Chosen strategy: hybrid.** It keeps the compute to about a day:
  1. The ablation grid (CE / WCE / triplet heads, and the baseline comparisons) trains on **cached frozen-backbone features**.
     Features are extracted once per backbone and preprocessing variant, and each head then trains in minutes.
  2. **One partial fine-tune** (ResNet50, `layer4` + head only, 224 px, about 10 epochs, heavy augmentation) covers the fine-tuning and augmentation requirements.
  3. State this compute constraint and the deviations it forces (224 px, partial fine-tuning, fewer epochs) in the report.
- Originally ran on **Google Colab** with a T4 GPU. Notebooks run end to end and resume from checkpoints on Drive.
- Roboflow workspace `mpala-cow-muzzle-dataset`, project `muzzle-annotation-0fzpo`, exported as `yolov8` (YOLO txt).
  The API key is stored as the Colab secret `ROBOFLOW_API_KEY`. **Never hard-code it.**
- Local fast disk is `/content/mpala_data/`: `by_animal/<id>/`, `labels_by_animal/<id>/`, `crops_300/<id>/`, `yolo_dataset/`.
- Persistent storage is `MyDrive/MPALA/`:
  - `week1/`: `manifest_kept.csv`, `metadata.csv`, `manual_exclusions.csv`, `splits/split_manifest.csv`,
    `splits/verification_report.txt`, `run_config.json`, `figures/`
  - `week2/`: `yolo/best.pt`, `yolo/test_metrics.json`, `crops_300.zip`, `crops_manifest.csv`, `cls_split.csv`,
    `preprocess_config.json`, `preprocessing_metrics.csv`, `baseline_results.csv`, `runs/<name>/{best.pt,history.csv,config.json,label_map.json}`
  - `week3/`: `wce_weights.csv`, `ablation_table.csv/.md`, `selected_models.json`, `runs/<name>/`, `figures/`
  - `src/`: shared Python modules. Each notebook writes them with `%%writefile mpala_src/...` and copies them here.
- Local (non-Colab) runs use these environment variables: `MPALA_DRIVE_ROOT`, `MPALA_DATA_ROOT`, `MPALA_DATA_SOURCE` (`roboflow` or `folder`),
  `MPALA_RAW_FOLDER`, `MPALA_YOLO_MODEL`, `MPALA_EPOCHS`, `MPALA_ARCH`, `MPALA_BATCH`, `MPALA_PK`.

## Shared modules (`MPALA/src/`)
| Module | Week | Contents |
|---|---|---|
| `split_by_animal.py` | 1 | `split_animals()` (greedy: each animal goes to the split furthest below its image-share target), `verify_split()` (checks no ID, MD5 or file overlap and nothing dropped), `make_split()`, `summarize()`. Has a CLI. |
| `muzzle_dataset.py` | 1 | `MuzzleDataset(root, animal_ids, files, transform, label_map, return_meta)` iterates per-animal folders; unknown animals get label `-1`. Also `make_dataloaders`, `seed_worker`, `default_transform` (300px, ImageNet normalisation). |
| `muzzle_roi.py` | 2 | `load_rgb`, `yolo_to_xyxy`, `square_box`, `crop_square` (10% pad, Lanczos 300×300), `center_box`, `box_iou`, `MuzzleCropper`. A crop's `roi_source` is `yolo`, `gt_fallback` or `center_fallback`. |
| `muzzle_preprocess.py` | 2 | `CLAHE` (on the LAB L channel), `UnsharpMask(sigma, amount, threshold)`, `MuzzleEnhance`, `build_transform`, `sharpness`, `rms_contrast`. All take and return PIL images. |
| `muzzle_train.py` | 2 | `MuzzleNet(arch)`: backbone + head `Linear→BN→ReLU→Dropout(0.3)→Linear`, with `.embed()`. Also `fit` (3-epoch frozen warm-up, backbone LR 0.1×, AMP, checkpoint/resume), `evaluate`, `extract_embeddings`, `reid_metrics`, `make_optimizer`, `make_scheduler`. |
| `muzzle_imbalance.py` | 3 | `class_weights(counts, scheme)` with schemes `inverse` (N/(C·n_c)), `inverse_sqrt`, `effective` (Cui et al. 2019) or `none`, normalised to mean 1. Also `counts_in_label_order`, `per_class_report`, `imbalance_metrics`. |
| `muzzle_augment.py` | 3 | `SaltPepperNoise`, `BlackoutMask`, `build_train_transform`, `augmentation_steps` |
| `muzzle_metric.py` | 3 | `batch_hard_triplet_loss`, `semi_hard_triplet_loss`, `PKSampler` (P=16 × K=4), `fit_feature_head` (CE/WCE/triplet on cached feature copies), `fit_partial_finetune`, `embed_loader`, `full_evaluation` (from embedding arrays) |
| `muzzle_infer.py` | 3–4 | `EmbeddingHead`, `MuzzleModel`, `load_model` (checkpoint contract), JPEG, timing, `MuzzleIdentifier` |

## Week 3 ablation runs (all ResNet50, enhanced input, same epochs, best epoch chosen by val rank-1)
| Run | Loss | Heavy aug |
|---|---|---|
| A | CE (reuses Week 2's `resnet50_enhanced` if its settings match) | ✗ |
| B | WCE | ✗ |
| C | CE | ✓ |
| D | WCE | ✓ |
| E | Triplet, 128-d, margin 0.2, batch-hard mining | ✓ |

The table columns are holdout accuracy, balanced accuracy, smallest-25 % accuracy, NCM accuracy (all models), and test rank-1, rank-5, mAP and one-shot,
plus Δ in percentage points vs run A. `selected_models.json` records `best_overall` (used for latency) and `embedding_128d` (used for t-SNE and JPEG tests).

## Week 4 — written, waiting on Week 3
`scripts/build_week4.py` + `src/mpala/muzzle_infer.py` (`MuzzleModel`, `EmbeddingHead`, `load_model`, `jpeg_roundtrip`, `cross_reid`,
`enrolment_scores`, `eer_threshold`, `time_ms`, `MuzzleIdentifier`). **The Week 3 port must write `outputs/week3/selected_models.json` in this format:**
`best_overall` and `embedding_128d` entries with `run`, `checkpoint` (absolute or relative to `DATA_ROOT`), `kind` (`head` = trained on cached
frozen-backbone features, `full` = fine-tuned `MuzzleModel(backbone, head)` state dict), `arch`, `img_size`, `enhance`; top-level `label_map`,
`preprocess`, `crop_size`. Checkpoint file: `{"model", "feat_dim", "cfg"}` plus `n_classes` (→ `FeatureHead`) or `embed_dim` (→ `EmbeddingHead`).
Week 3's triplet head should therefore be `muzzle_infer.EmbeddingHead`, and the partial fine-tune a `muzzle_infer.MuzzleModel`.

Original plan:
Load the models named in `week3/selected_models.json` and the modules in `MPALA/src/`. Then:
- **JPEG robustness (Student A):** re-encode the test crops, or the raw images before cropping, at quality 100 / 50 / 25 with Pillow.
  Report re-ID rank-1 / mAP, and holdout accuracy where it applies, at each tier.
- **Latency (Student B):** model load time and mean ms/image on CPU vs GPU, with warm-up runs and `torch.cuda.synchronize()`.
  Ideally report both the classifier alone and end-to-end (YOLO detect → crop → enhance → embed, using `muzzle_roi.MuzzleCropper`).
- **t-SNE (Student B):** project the 128-d FaceNet embeddings of the test (and val) animals to 2D, coloured by `animal_id`, to show cluster separation.
- Final report and a live demo notebook: register a new cow from a few photos, then identify a query image.

## Outstanding manual items (from the notebook checklists)
- Week 1, §1: fill the field-protocol placeholders (devices, session dates, farm/location).
- Fill in `metadata.csv` (breed, sex, age) and re-run §4.1.
- Review the flagged images and add rejects to `manual_exclusions.csv`.
- Roboflow strips EXIF data, so for capture-time and device EDA use `DATA_SOURCE='folder'` with the raw photos.
  If the Roboflow version applies a Resize step, the resolution EDA shows the export size, not the original photo size.
- In the report, state that the 70/15/15 split replaces the brief's 70/30, and explain the closed-set vs re-ID evaluation protocol.

## Conventions for working on this project
- Notebooks stand alone: each one reads only the previous weeks' outputs from Drive, and asserts with a clear message if they are missing.
- Do not label notebook sections with an owner or Student A/B. End each notebook with its findings (`scripts/weekN_findings.md`), a deliverable checklist and a hand-off note.
- Photos were taken at **Mpala Research Centre, Laikipia County, Kenya**, with smartphones and a telephoto camera, cattle restrained in a crush / head-gate.
- Week 4 latency numbers were measured under CPU contention and are not reliable; the user chose not to re-run them (2026-11-30).
- New reusable code goes in a `mpala_src/*.py` module through `%%writefile`, and is then copied to `MPALA/src/`.
- Choose models and epochs on **val animals only**. Never tune on test animals.
