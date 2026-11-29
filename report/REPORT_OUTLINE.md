# MPALA Final Report: Outline

Working outline for the DSA4050A final report (due Week 13). Each section names its owner, the rubric points it supports and its source files.
**[RESULT]** marks a number that comes from a run that hasn't finished yet. Fill these in from `outputs/weekN/` once the run completes.
Everything else in this outline already comes from finished runs or fixed design decisions.

Target length: about 12–15 pages plus appendices. Every figure listed below already has a generator in a notebook.

---

## 0. Front matter
- Title: *MPALA: Muzzle Pattern Analysis and Livestock Authentication with Deep Metric Learning*
- Course, lecturer, team, date, repo link
- **Division of work** (rubric: 15 pts, "documented A/B task division"). Give one table per week, taken from the brief, and add a column for what each student actually delivered:

  | Week | Student A (Lesala) | Student B (Calvin Gacheru) |
  |---|---|---|
  | 1 | Field protocol, metadata parsing | Loader, animal-level split |
  | 2 | CLAHE + unsharp pipeline | YOLO ROI, ResNet50/VGG16_BN baselines |
  | 3 | WCE weights | Augmentation, Triplet/FaceNet, partial fine-tune |
  | 4 | JPEG robustness | Latency, t-SNE, demo |

## Abstract (write last, about 200 words)
Cover the problem, the data (4,986 images, 242 animals), the pipeline (YOLO → crop → CLAHE + unsharp → ResNet50 → 128-d embedding), the headline test rank-1 and mAP **[RESULT]**, the JPEG and latency findings **[RESULT]**, and the main limitation (CPU-only compute).

## 1. Introduction
- Motivation: ear tags and branding are invasive and can be lost, cloned or altered. The muzzle bead-and-ridge pattern is unique and permanent, like a fingerprint.
- Task framing: this is **re-identification** (recognising animals never seen in training), not closed-set classification. That framing drives the rest of the report.
- Contributions, as 4–5 bullets: leakage-free animal split, automated ROI extraction, the imbalance/augmentation/triplet ablation, the robustness study, and a register/identify demo.

## 2. Related work (short, about 1 page)
- Cattle muzzle biometrics (classical texture features such as SIFT/LBP, then CNN approaches)
- Transfer learning from ImageNet backbones (VGG, ResNet, Wide ResNet)
- Metric learning: FaceNet triplet loss, batch-hard mining (Hermans et al. 2017)
- Class imbalance: weighted CE, effective number of samples (Cui et al. 2019)

## 3. Data and field protocol: *Student A* (10 pts field capture)
- **3.1 Capture protocol:** devices, distance, lighting, sessions (7 Nov morning and evening, 9 Nov morning) and location. **TODO (Lesala):** devices and farm details are still placeholders in Week 1 §1.
- **3.2 Ingestion:** Roboflow v2 export, ID taken from the image tag with the filename as fallback, and the 313 HEIC images recovered that the Colab run lost.
- **3.3 Cleaning:** tag typo `0656`→`066`, one image tagged with two animals removed, `L11` and `M6` dropped (≤ 3 images). Mention the `MM105`/`M105` question. Result: 4,986 images, 242 animals.
- **3.4 EDA:** 4–63 images per animal (median 17), imbalance ratio 15.8, 29 animals with fewer than 10 images, 11 % of images without a box, median box covering 21 % of the frame, smallest side 780 px.
  - Figures: images-per-animal histogram, resolution distribution, box-size distribution (from `outputs/week1/figures/`).
- **3.5 Limitations:** no breed, sex or age metadata; Roboflow strips EXIF.

## 4. Split hygiene and evaluation protocol: *Student B* (15 pts)
- **4.1 Animal-level split, 70/15/15:** train 169 animals / 3,477 images, val 34 / 747, test 39 / 762. Give the greedy assignment algorithm.
  - **Deviation:** the brief says 70/30, and the preprocessing guide says 70/15/15. Justify the separate val set: model and epoch selection never touches the test animals.
- **4.2 Verification:** zero overlap in ID, MD5 or filename; nothing dropped; reproducible from the CLI with seed 42; MD5 checks between weeks. Quote `splits/verification_report.txt`.
- **4.3 Why Roboflow's split was discarded:** it is random by image, so the same animals appear in train and test.
- **4.4 Two evaluation tracks**
  - *Closed-set:* an 80/20 image split inside the train animals (`cls_split.csv`), reporting holdout accuracy, balanced accuracy and loss curves.
  - *Re-ID:* nearest neighbour on L2-normalised embeddings for val and test animals, reporting rank-1, rank-5, mAP and one-shot accuracy. Val chooses, and test is reported once.
  - Diagram: data → split → which metric each split feeds.

## 5. Preprocessing and ROI detection: *A: 5.2, B: 5.1* (20 pts)

### 5.1 YOLO muzzle detector (Student B)
A YOLO detector was trained on the hand-drawn muzzle boxes of **train animals only**, with its epoch chosen on val animals, at 320 px input.
On the 762 images of the 39 unseen test animals it reaches **mAP@0.5 = 0.856** and mAP@0.5:0.95 = 0.405 (precision 0.842, recall 0.845), at 50.8 ms/image on CPU.

Each detection becomes a square crop with 10 % padding, resized to 300×300 with Lanczos. When YOLO finds nothing, the crop falls back to the hand-drawn box if one exists, otherwise to a centre crop.

| Split | Images | YOLO detected | Mean conf. | Median IoU vs hand box | IoU > 0.5 |
|---|---|---|---|---|---|
| Train | 3,477 | 92.4 % | 0.73 | 0.83 | 95.4 % |
| Val | 747 | 90.5 % | 0.70 | 0.80 | 90.8 % |
| Test | 762 | 91.7 % | 0.73 | 0.74 | 90.2 % |

Crop sources across all 4,986 images: **YOLO 4,589 (92.0 %)**, hand-box fallback 103 (2.1 %), centre fallback 294 (5.9 %).
- On the 556 images with no hand-drawn box, YOLO still found a muzzle in 261, so automation recovered about half the unannotated images. The other 294 use the centre crop.
- On test animals, 699 of 762 crops come from YOLO (48 centre, 15 hand-box).
- IoU against the hand boxes has a median of 0.81 and a lower quartile of 0.71 across all 4,328 annotated images. The test median (0.74) is lower than train (0.83), which is the expected generalisation gap to unseen animals.

Figures: `01_roi_quality.png`, `yolo_roi_on_unseen_test_animals.png`, `yolo_roi_where_no_box_was_hand_drawn.png`, `worst_yolo_boxes_lowest_iou_.png`, `missed_by_yolo_fallback_used_.png`, and `yolo/BoxPR_curve.png`.

### 5.2 CLAHE + unsharp mask (Student A)
CLAHE runs on the L channel of LAB (clip limit 2.0, 8×8 tiles), then an unsharp mask (σ = 1.5, amount 1.0, threshold 2). Parameters were chosen from the sweeps in `04_clahe_sweep.png` and `05_unsharp_sweep.png`.

| Variant | Median sharpness (Laplacian var.) | Median RMS contrast |
|---|---|---|
| Raw crop | 917 | 0.221 |
| CLAHE | 2,671 | 0.232 |
| Unsharp only | 3,435 | 0.236 |
| **CLAHE + unsharp** | **9,593 (10.5×)** | **0.271 (+23 %)** |

The two steps compound: together they sharpen far more than either alone. Figures: `02_preprocessing_before_after.png`, `03_preprocessing_zoom.png`.

**Important for the discussion:** the enhancement makes ridges visibly clearer, but it does **not** help the ImageNet-pretrained models (§6.2). Raw crops score slightly higher. The likely reason is that ImageNet features were learned on natural-contrast images, and the strong contrast boost moves the input away from that distribution. Fine-tuning deeper layers (run G) is the test of whether the network can learn to use the enhanced detail.

### 5.3 Pipeline order: detect → crop → enhance
YOLO sees raw pixels, and enhancement is applied only to the 300×300 muzzle crop, so background texture is never amplified.

### 5.4 No rotation alignment
There are no nostril landmarks to align to, so ±15° rotation augmentation covers tilt instead.

## 6. Models and training: *B, with A on WCE* (25 pts)
- **6.1 Compute constraint:** no GPU. Give the measured CPU speeds (ResNet50 at 300 px takes about 58 min/epoch) and the hybrid strategy that follows from them: frozen-feature heads plus one partial fine-tune.
  - **Deviations:** 224 px for the fine-tune, `layer4` + head only, 10 epochs. These must be stated explicitly.
- **6.2 Week 2 baselines**

  *Setup.* Following the hybrid strategy (§6.1), each baseline trains the head `Linear→BN→ReLU→Dropout(0.3)→Linear` on **cached frozen ImageNet features** of the 300×300 crops.
  Training runs 50 epochs at batch 64 with weight decay 1e-4, a 3-epoch warm-up and cosine LR decay. SGD uses LR 0.05, and the Adam run uses its own LR.
  The best epoch is chosen by val rank-1. Each head trains in 1–2 minutes on CPU.

  | Run | Best epoch | Holdout acc. | Holdout top-5 | Val rank-1 | Test rank-1 | Test rank-5 | Test mAP | Test one-shot |
  |---|---|---|---|---|---|---|---|---|
  | ResNet50, enhanced, SGD | 34 | 86.1 % | 94.9 % | 87.0 % | 89.6 % | 95.0 % | 0.482 | 44.3 % |
  | ResNet50, enhanced, Adam | 38 | 86.4 % | 94.9 % | 88.9 % | 90.3 % | 94.9 % | 0.479 | 43.9 % |
  | VGG16_BN, enhanced, SGD | 44 | 85.3 % | 93.2 % | 87.0 % | 87.9 % | 95.3 % | 0.470 | 43.8 % |
  | **ResNet50, raw, SGD** | 35 | **88.6 %** | **95.7 %** | **90.6 %** | **90.4 %** | **95.5 %** | **0.520** | **46.6 %** |

  *Reference with no training:* nearest neighbour on raw ImageNet features gives test rank-1 / mAP of 87.9 % / 0.374 (ResNet50 raw), 85.3 % / 0.342 (ResNet50 enhanced) and 90.3 % / 0.416 (VGG16_BN enhanced) (`imagenet_feature_reid.csv`).
  The trained heads mainly improve **mAP (+0.10 to +0.15)**: retrieving *all* images of a cow, not just the top match.

  *Controlled comparisons* (`baseline_effects_pp.csv`, positive = first option better, in points):
  - ResNet50 vs VGG16_BN (enhanced, SGD): +0.9 holdout, +1.7 test rank-1, +1.2 mAP.
  - SGD vs Adam (ResNet50, enhanced): −0.3 holdout, −0.7 rank-1, +0.4 mAP. The optimiser makes almost no difference.
  - Enhanced vs raw (ResNet50, SGD): −2.5 holdout, −0.8 rank-1, **−3.8 mAP**. With frozen features, enhancement hurts (see §5.2).

  *Selection:* `week2_selection.json` records `resnet50_raw_sgd` as best overall by val rank-1.
  Week 3 still builds on `resnet50_enhanced`, because the brief makes CLAHE part of the pipeline. Report this honestly and use Week 3 to show whether augmentation and fine-tuning recover the gap.

  *Gaps to state:* rank-1 on test is high (about 90 %), but one-shot accuracy is only about 45 %. One-shot accuracy matches against a single enrolment photo per cow, which is close to how the system would be used in the field, so this is the number to improve.

  Figures: `06_curves_*.png` (loss and accuracy per run), `07_curves_comparison.png`, `08_test_neighbours.png`.
- **6.3 Weighted cross-entropy (Student A):** the weighting schemes (inverse, inverse-sqrt, effective number), the chosen weight vector and its spread **[`week3/wce_weights.csv`]**.
- **6.4 Heavy augmentation:** ±15° rotation, horizontal flip, brightness jitter, Gaussian blur, salt-and-pepper noise and blackout masks, in the fixed order. Show an augmentation-grid figure.
  - Offline augmented views (4 per image) for the head runs, and online augmentation for the fine-tune.
  - **Horizontal-flip discussion:** a mirrored muzzle is a different print, so flipping may create "new" patterns that confuse identity. Back this up with the ablation if the numbers allow it.
- **6.5 Triplet / FaceNet:** 128-d embedding, margin 0.2, batch-hard mining, P×K = 16×4 sampler.
- **6.6 Partial fine-tune (run G):** head warm-started from run E, `layer4` unfrozen, val rank-1 per epoch **[RESULT]**.

## 7. Results
- **7.1 Ablation table (A–G):** holdout accuracy, balanced accuracy, smallest-25 % accuracy, NCM accuracy, and test rank-1/rank-5/mAP/one-shot, plus Δ in points vs run A **[RESULT: `week3/ablation_table.md`]**.
  - Discuss separately: WCE effect (A→B, C→D), augmentation effect (A→C, B→D, F→E), triplet vs CE, and what fine-tuning adds (E→G).
- **7.2 Per-class view:** do the smallest classes gain from WCE? **[RESULT]**
- **7.3 Selected models:** `best_overall` and `embedding_128d` from `selected_models.json`, and why each was chosen (val rank-1).

## 8. Robustness and deployment: *A: 8.1, B: 8.2–8.3* (15 pts)
- **8.1 JPEG compression:** Q100 / 50 / 25, plus a Q10 stress tier, at both crop level and full-photo level.
  - Same-quality and cross-quality re-ID (gallery at Q100, queries compressed), file size and PSNR per tier **[RESULT: `week4/jpeg_robustness.csv`]**.
  - Practical takeaway: what quality setting field phones can safely use.
- **8.2 Latency:** model load time, ms/image at several batch sizes, a CPU thread sweep, and end-to-end per-stage timing (detect → crop → enhance → embed) **[RESULT: `latency_*.csv`]**.
  - GPU column: from a Colab T4 run if done, otherwise state that no GPU was available.
- **8.3 t-SNE:** 128-d test and val embeddings coloured by animal, the cosine silhouette score, and the same plot for raw ImageNet features as a baseline **[RESULT: `tsne_*`]**.
- **8.4 Open-set verification:** EER threshold chosen on val, with false-accept and false-reject rates on test **[RESULT: `open_set_test.csv`]**.

## 9. Live demo (Week 4 §7)
- Register a cow from 3 photos, identify a query image, and reject an unknown cow using the threshold. Include screenshots and the `demo_queries.csv` results.
- How to run it (`NEW_COW_DIR`, `QUERY_IMAGE`).

## 10. Discussion
- What worked, and what didn't (fill in from the ablation).
- Failure cases: low-IoU crops, mud or mucus, motion blur. Use the nearest-neighbour figure.
- Threats to validity: three capture sessions over two days, a single herd, test identities that may change with age, and the `MM105`/`M105` question.
- Effect of the compute constraint on the conclusions (partial fine-tune, 224 px).

## 11. Conclusion and future work
- Full fine-tune at 300 px on a GPU, Wide ResNet50, ArcFace-style losses, more sessions per animal (longitudinal), and on-device (mobile) inference.

## References
FaceNet (Schroff et al. 2015), batch-hard triplet (Hermans et al. 2017), ResNet (He et al. 2016), VGG (Simonyan & Zisserman 2015), CLAHE (Zuiderveld 1994), YOLO (Ultralytics), class-balanced loss (Cui et al. 2019), and the cattle-muzzle literature cited in the course brief.

## Appendices
- A. Reproducibility: `uv sync`, the notebook build and execute commands, seed 42, and the MD5 manifest.
- B. Module reference (`src/mpala/*`).
- C. Full per-run hyperparameters (`config.json` from each run).

---

### Rubric coverage check
| Rubric item | Pts | Sections |
|---|---|---|
| Field image capture | 10 | 3 |
| Split hygiene | 15 | 4 |
| CLAHE + YOLO ROI | 20 | 5 |
| Fine-tuning + WCE / aug / triplet | 25 | 6, 7 |
| JPEG, latency, t-SNE | 15 | 8 |
| Report, docs, A/B division | 15 | 0, all, appendices |
