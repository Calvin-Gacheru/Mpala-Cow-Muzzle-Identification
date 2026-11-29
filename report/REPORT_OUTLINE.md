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
Livestock identification underpins disease tracing, breeding records, theft prevention and insurance. The usual methods all have drawbacks.
Ear tags fall out, tear ears and can be swapped. Hot-iron and freeze branding are painful and can be altered. RFID implants need readers and can fail or be removed.
None of these lets a farmer, vet or ranger confirm an animal's identity from a photograph.

The bovine muzzle offers that possibility. Its skin carries a pattern of raised beads separated by ridges and grooves. The pattern is formed before birth, stays stable throughout the animal's life, and differs between individuals, much like a human fingerprint.
A close-up smartphone photo is enough to capture it, which makes muzzle-print recognition a cheap, non-invasive biometric.

This project builds and evaluates such a system on 4,986 field photos of 242 cattle. We frame the task as **re-identification**: the deployed system must recognise cows it has never seen in training, after they are enrolled from a few photos.
That differs from closed-set classification, where every test animal also appears in the training data. Re-identification is what a real herd needs, because new animals are born and bought every season.
It is also why this report evaluates mainly on animals held completely out of training (§4).

Our contributions are:
1. **A leakage-free dataset protocol.** A 70/15/15 split by `animal_id`, verified to have zero overlap in IDs or image content, reproducible from a script with a fixed seed.
2. **Automated muzzle extraction.** A YOLO detector trained and evaluated on separate animals, followed by CLAHE contrast enhancement and unsharp-mask sharpening of the crop.
3. **A controlled ablation** of weighted cross-entropy, heavy augmentation and triplet (FaceNet) loss on ImageNet-pretrained backbones, plus one partial fine-tune, all evaluated by re-identification on unseen animals.
4. **A deployment study.** Robustness to JPEG compression, CPU inference latency, t-SNE of the 128-d embeddings, and an open-set threshold for rejecting unknown cows.
5. **A working demo** that registers a new cow from three photos and identifies new query images.

## 2. Related work
**Muzzle-print biometrics.** The muzzle print has been accepted as an identifier for cattle since the early twentieth century, when ink impressions on paper were used to settle ownership and insurance claims.
Computer-vision work first used hand-crafted local features such as SIFT, SURF and LBP texture descriptors on the bead-and-ridge pattern, matched by keypoint correspondences or classical classifiers.
More recent work replaces these with convolutional networks trained on muzzle images, which report higher accuracy on larger herds [cite 2–3 muzzle papers from the course reading list; **verify each reference before submission**].
Many published results split data by image rather than by animal, so the same cows appear in training and testing. This inflates the accuracy, and it is the leak our protocol in §4 is designed to prevent.

**Transfer learning.** Networks pretrained on ImageNet, such as VGG (Simonyan & Zisserman, 2015) and ResNet (He et al., 2016), provide generic texture and edge features that transfer well to small specialised datasets.
The usual recipe freezes the pretrained backbone, trains a new head, and then optionally fine-tunes deeper layers at a lower learning rate. Our compute budget dictates this staged approach (§6.1).

**Metric learning for re-identification.** FaceNet (Schroff et al., 2015) trains an embedding in which images of the same identity lie close together and others far apart, using a triplet loss with a margin.
Hermans et al. (2017) showed that *batch-hard* mining with P×K batches (P identities, K images each) makes triplet training effective for person re-identification.
Because recognition then works by nearest-neighbour search in the embedding space, new identities can be enrolled without retraining. That property is exactly what livestock identification needs.

**Class imbalance.** Weighted cross-entropy scales each class's loss by a weight that falls as the class grows, typically the inverse of its frequency.
Cui et al. (2019) proposed weighting by the *effective number of samples*, which tempers the extreme weights inverse frequency gives very small classes. Our herd has between 4 and 63 photos per animal, so both schemes are compared (§6.3).

**Image enhancement.** Contrast-limited adaptive histogram equalisation (CLAHE; Zuiderveld, 1994) boosts local contrast without amplifying noise in flat regions. Combined with unsharp masking, it is a standard way to bring out ridge detail in fingerprint images and, by analogy, muzzle prints.

## 3. Data and field protocol: *Student A* (10 pts field capture)
- **3.1 Capture protocol:** devices, distance, lighting, sessions (7 Nov morning and evening, 9 Nov morning) and location. **TODO (Lesala):** devices and farm details are still placeholders in Week 1 §1.
- **3.2 Ingestion:** Roboflow v2 export, ID taken from the image tag with the filename as fallback, and the 313 HEIC images recovered that the Colab run lost.
- **3.3 Cleaning:** tag typo `0656`→`066`, one image tagged with two animals removed, `L11` and `M6` dropped (≤ 3 images). Mention the `MM105`/`M105` question. Result: 4,986 images, 242 animals.
- **3.4 EDA:** 4–63 images per animal (median 17), imbalance ratio 15.8, 29 animals with fewer than 10 images, 11 % of images without a box, median box covering 21 % of the frame, smallest side 780 px.
  - Figures: images-per-animal histogram, resolution distribution, box-size distribution (from `outputs/week1/figures/`).
- **3.5 Limitations:** no breed, sex or age metadata; Roboflow strips EXIF.

## 4. Split hygiene and evaluation protocol: *Student B* (15 pts)

### 4.1 Animal-level split
All 4,986 images are partitioned by `animal_id`, so every photo of a given cow lands in the same split.
The splitter shuffles the animals with a fixed seed and then greedily assigns each to whichever split is furthest below its target share of images. The targets are 70 / 15 / 15 %. The seed is 42.

| Split | Animals | Images | Image share | Animal share |
|---|---|---|---|---|
| Train | 169 | 3,477 | 69.7 % | 69.8 % |
| Val | 34 | 747 | 15.0 % | 14.0 % |
| Test | 39 | 762 | 15.3 % | 16.1 % |

**Deviation from the brief.** The brief asks for a 70/30 train/test split, but we use the lecturer's preprocessing guide's 70/15/15. The extra validation animals are used for every choice: epochs, hyperparameters, preprocessing settings and model selection.
As a result the test animals are scored exactly once, by the final models, and the reported test numbers are not biased by tuning.

### 4.2 Verification
`split_by_animal.verify_split()` checks the split and writes `outputs/week1/splits/verification_report.txt`. Every check passes:
- Every image is assigned exactly once (4,986 images), and nothing was dropped.
- No `animal_id` is shared between any pair of splits.
- No identical image appears in two splits. This is checked by MD5 hash, which catches duplicates that were uploaded under different names.
- Each of the 242 animals lives in exactly one split.

The split is reproducible: running `python -m mpala.split_by_animal` regenerates the same assignment. Each later week checks the images' MD5 hashes against the Week 1 manifest, so every experiment uses byte-identical data.
DataLoaders are seeded, with a seeded generator and `seed_worker`, so shuffling and augmentation are repeatable.

### 4.3 Why Roboflow's split was discarded
The Roboflow export comes with its own train/valid/test split, made randomly by image. Under that split most cows have photos in both train and test.
A model can then score well by recognising near-duplicate photos of animals it has already seen, which says nothing about new animals. We pooled the export and re-split it by animal.

### 4.4 Two evaluation tracks
Splitting by animal means a softmax classifier cannot be scored on val or test cows: their classes do not exist in its output layer. We therefore measure two things separately.

- **Closed-set classification (train animals only).** Each train animal's images are split 80/20 at image level into *fit* and *holdout* (`week2/cls_split.csv`). Classifiers train on fit, and we report holdout accuracy, top-5, balanced accuracy, and accuracy on the smallest 25 % of classes. This track produces the loss and accuracy curves the brief asks for.
- **Re-identification (val and test animals, the deployment task).** Every model is used as an embedding extractor, and the outputs are L2-normalised. Each query image of a held-out animal is matched by nearest neighbour against the other images (the gallery). We report:
  - rank-1 and rank-5: the correct cow is the top match, or in the top 5.
  - mAP: how highly *all* of the cow's other images rank.
  - one-shot accuracy: the gallery holds a single image per cow, which mimics enrolling from one photo.

Val animals choose the epoch and the model, and test animals are reported once.

![Figure 4.1: Split and evaluation protocol](figures/split_protocol.png)

*Figure 4.1. The data is split by animal into train, val and test. Train animals are further split by image into fit and holdout for closed-set classification. Val and test animals are never seen in training and are evaluated by nearest-neighbour re-identification: val chooses the model, and test is reported once.* (Generated by `scripts/draw_split_diagram.py`.)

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
- **6.1 Compute constraint**

  The project started on Google Colab with a T4 GPU. Colab compute ran out after Week 1, so all training from Week 2 onward ran on a laptop CPU: 4 physical / 8 logical cores, about 15 GB RAM, and no CUDA GPU.
  We measured training and inference speed before planning the experiments (4 threads, batch 16):

  | Model | Training | Inference |
  |---|---|---|
  | ResNet50 at 300 px | 1,340 ms/img (about 58 min/epoch) | 300 ms/img |
  | ResNet50 at 224 px | 536 ms/img (about 23 min/epoch) | 152 ms/img |
  | ResNet18 at 224 px | 185 ms/img (about 8 min/epoch) | 60 ms/img |

  At these speeds, fully fine-tuning ResNet50 at 300 px for the 30–50 epochs the brief suggests would take 30–48 hours *per run*, and the ablation needs about ten runs. We therefore used a **hybrid strategy**:
  1. **Frozen-feature heads.** Each backbone (ResNet50, VGG16_BN) runs once over every crop, for each preprocessing variant (raw and enhanced), and the features are cached. Every baseline and ablation head then trains on the cached features in 1–2 minutes. Heavy augmentation is applied *offline*: 4 augmented copies of every fit image are passed through the frozen backbone, and each epoch samples one copy per image.
  2. **One partial fine-tune.** ResNet50 with only `layer4` and the head trainable, at 224 px, with online heavy augmentation and triplet loss, for 10 epochs. The head is warm-started from the best triplet head. This run covers the brief's requirement to fine-tune with augmentation.

  **Deviations caused by the CPU, to state plainly:**
  - The fine-tune runs at 224 px instead of 300 px.
  - Only `layer4` is fine-tuned, not the whole network.
  - It runs for 10 epochs instead of 30–50.
  - Offline augmentation provides only 4 fixed views per image, not a fresh view every epoch.

  Wide ResNet50 was not trained. All design choices were made on val animals, so these limits lower the absolute accuracy but do not bias the comparisons between runs.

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

All seven runs use ResNet50 on enhanced (CLAHE + unsharp) crops. Runs A–F train a head on frozen 300 px features for the same number of epochs. Run G fine-tunes `layer4` plus the head at 224 px.
Every run picks its best epoch by val rank-1, and test animals are scored once. Source: `outputs/week3/ablation_table.csv`.

### 7.1 Ablation table
Closed-set columns are measured on the holdout images of the 169 train animals; re-ID columns on the 39 unseen test animals. For triplet runs (E–G), which have no softmax layer, holdout accuracy is the nearest-class-mean (NCM) accuracy. Δ is in percentage points vs run A.

| Run | Loss | Aug | Holdout acc | Balanced acc | Smallest-25 % acc | NCM acc | Val rank-1 | Test rank-1 | Test rank-5 | Test mAP | Test one-shot | Δ rank-1 | Δ mAP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **A** | CE | ✗ | **86.7 %** | 88.0 % | 89.7 % | **84.4 %** | 87.8 % | **90.0 %** | **95.3 %** | **0.480** | **44.9 %** | — | — |
| B | WCE | ✗ | 86.1 % | 87.6 % | 89.7 % | 81.2 % | 87.1 % | 89.5 % | 94.9 % | 0.473 | 44.5 % | −0.5 | −0.6 |
| C | CE | ✓ | 85.1 % | 87.5 % | 93.1 % | 79.8 % | **88.0 %** | 88.1 % | 94.8 % | 0.456 | 41.9 % | −2.0 | −2.4 |
| D | WCE | ✓ | 85.9 % | **88.1 %** | **94.3 %** | 80.5 % | 87.4 % | 87.4 % | 93.8 % | 0.460 | 42.8 % | −2.6 | −1.9 |
| E | Triplet 128-d | ✓ | 69.3 % | 76.3 % | 89.7 % | 69.3 % | 84.7 % | 81.9 % | 91.9 % | 0.444 | 41.5 % | −8.1 | −3.6 |
| F | Triplet 128-d | ✗ | 67.2 % | 73.6 % | 81.6 % | 67.2 % | 83.0 % | 84.4 % | 92.9 % | 0.428 | 39.2 % | −5.6 | −5.1 |
| G | Triplet 128-d, fine-tune | ✓ | 76.9 % | 82.4 % | **94.3 %** | 76.9 % | 84.9 % | 84.9 % | 94.1 % | 0.466 | 43.6 % | −5.1 | −1.3 |

Figures: `04_ablation_2x2.png`, `05_ablation_bars.png`, `06_recall_by_class_size.png`, `07_training_curves_all.png`.

**How big is a real difference?** The holdout set has 693 images, so 1 point is about 7 images. The val and test sets have 747 and 762 images, so 1 point of rank-1 is about 7–8 queries.
The smallest-25 % column covers only **87 holdout images**, so each image is 1.15 points, and the +3.4 to +4.6 point gains there are 3–4 images.
These are single-seed runs, so differences below about 1–2 points should be read as ties.

### 7.2 Effect of weighted cross-entropy (A→B, C→D)
WCE uses inverse-frequency weights normalised to mean 1. They range from 0.25 (50 fit images) to 4.2 (3 fit images), with a median of 0.90 (`wce_weights.csv`, `01_wce_weights.png`).
- **Without augmentation (A→B),** WCE changes nothing meaningful: −0.6 holdout, −0.4 balanced accuracy, 0.0 on the smallest classes, −0.5 test rank-1.
- **With augmentation (C→D),** it gives +0.8 holdout, +0.6 balanced accuracy and +1.2 on the smallest classes (one image), but −0.7 test rank-1.
- WCE lowers the NCM accuracy in both pairs (−3.2 and +0.7). Reweighting the softmax does not make the embedding space itself fairer.

**Conclusion:** at an imbalance ratio of 15.8 with a median of 17 images per cow, imbalance is not what limits accuracy here, and WCE does not help.
It is designed to fix a classifier's bias toward large classes. Re-identification of unseen cows does not use the classifier at all, so WCE cannot help it directly.

### 7.3 Effect of heavy augmentation (A→C, B→D, F→E)
- **Smallest classes improve:** +3.4 (A→C) and +4.6 (B→D) points. This is the only metric where augmentation consistently helps the classifier heads, though it rests on 3–4 images.
- **Everything else drops slightly for the CE heads:** −1.6 holdout and −2.0 test rank-1 (A→C), −0.5 holdout and −2.1 test rank-1 (B→D). Val rank-1 is flat (+0.2, +0.3).
- **For the triplet head (F→E)** augmentation helps closed-set (+2.1 NCM, +8.1 smallest-25 %) and val rank-1 (+1.7), but test rank-1 falls 2.5 points while mAP rises 0.016. The test effect is mixed.

**Why augmentation does little here.** Runs C–E augment *offline*: 4 augmented copies of each image go through a **frozen** backbone.
A frozen ImageNet network cannot learn to ignore rotation, blur or blackout, so the head sees features that are noisier, not more varied in a useful way. Augmentation can only teach invariance when the layers producing the features are trained, which is what run G does.
The horizontal flip also turns each muzzle print into a mirror pattern that no real cow has (§6.4). The ablation cannot separate the flip's effect from the rest of the augmentation pipeline, because all augmentations were applied together.

### 7.4 Triplet loss vs cross-entropy (A vs F, C vs E)
On frozen features, the 128-d triplet heads lose to CE heads on every metric: test rank-1 −5.6 (A vs F) and −6.2 (C vs E), mAP −0.05 and −0.01.
Triplet loss compresses 2,048-d features into 128-d using only pairwise comparisons. With 169 training identities and a frozen backbone, it has less signal to work with than a 169-way classifier, whose penultimate layer turns out to be a strong embedding as well.
Note that the triplet runs' closed-set accuracy (67–69 %) is NCM accuracy, not softmax accuracy, so it is not directly comparable to the CE rows.

### 7.5 What partial fine-tuning adds (E→G)
Run G starts from run E's head and also trains ResNet50's `layer4`, at 224 px with online augmentation. Training took 3.8 hours (10 epochs of about 23 minutes each).
- Compared with E: +7.6 holdout/NCM, +6.1 balanced accuracy, +4.6 smallest-25 %, **+3.0 test rank-1, +0.023 mAP, +2.1 one-shot.** G is the best triplet model on every test metric.
- Its smallest-25 % accuracy (94.3 %) ties the best run D.
- It still trails the plain CE head (A) by 5.1 points of test rank-1 and 0.014 mAP. It runs at 224 px against A's 300 px, so part of the gap is resolution.

Training curve (`runs/G_finetune_triplet_aug_history.csv`): epoch 0 (E's head on the 224 px backbone, before any update) scores val rank-1 83.3 %.
The first epoch drops to 76.8 % as unfreezing `layer4` disturbs the pretrained features, then val rank-1 climbs steadily to **84.9 % at epochs 9–10**, and val mAP rises from 0.466 to 0.499.
The share of triplets still violating the margin falls from 97 % to 73 %. The best epoch is the last one and the curve has not flattened, so **G is under-trained**: more epochs, or the full 300 px, would likely help. This is the clearest cost of the CPU constraint (§6.1).

### 7.6 Comparison with Week 2
Run A matches Week 2's `resnet50_enhanced_sgd` head (test rank-1 90.0 % vs 89.6 %, mAP 0.480 vs 0.482), which confirms the two weeks are consistent.
The best Week 2 model, the head on **raw** crops (`resnet50_raw_sgd`: test rank-1 90.4 %, mAP 0.520, one-shot 46.6 %), is still the best model on test mAP and one-shot accuracy across both weeks.
Neither WCE, offline augmentation nor triplet loss beat a plain cross-entropy head on frozen features in this setting.

### 7.7 Selected models
`selected_models.json` records the two models carried into Week 4. Both were chosen on val animals only:
- **`best_overall` = C_ce_aug.** It has the highest val rank-1 (88.0 %, vs A's 87.8 %). On test it scores 88.1 % rank-1, 2 points below A. Choosing by val and accepting a lower test score is the correct protocol; reporting A instead because it scored better on test would be tuning on test.
- **`embedding_128d` = G_finetune_triplet_aug.** It is the best 128-d model on val (84.9 %) and is used for the t-SNE and JPEG experiments.

### 7.8 Summary of findings
1. A cross-entropy head on frozen ImageNet ResNet50 features is a strong baseline: about 90 % test rank-1 on cows never seen in training.
2. WCE does not help at this level of imbalance.
3. Offline augmentation through a frozen backbone helps only the smallest classes and slightly hurts re-ID.
4. Triplet loss needs a trainable backbone. On frozen features it is the weakest option; with `layer4` fine-tuned it gains 3 points of rank-1 and is still improving when training stops.
5. One-shot accuracy stays at 39–47 % for every model. Matching from a single enrolment photo is the open problem, and the demo enrols each cow from 3 photos for that reason.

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
