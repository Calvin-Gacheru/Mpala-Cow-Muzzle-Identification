---
title: "MPALA: Muzzle Pattern Analysis and Livestock Authentication"
subtitle: "Identifying individual cattle from muzzle-print photographs with deep metric learning"
course: "DSA4050A Deep Learning for Computer Vision · Term Project"
institution: "United States International University – Africa"
lecturer: "Dr. Edward Ombui"
authors: "Lesala · Calvin Gacheru"
date: "December 2026"
repo: "github.com/Calvin-Gacheru/Mpala-Cow-Muzzle-Identification"
---

<section class="abstract">

## Abstract

Ear tags, brands and RFID implants are invasive, can be lost or tampered with, and cannot be checked from a photograph. The bovine muzzle carries a bead-and-ridge pattern that is unique to each animal and stable for life, which makes it a natural biometric. We built and evaluated an end-to-end muzzle-print identification system on **4,986 field photographs of 242 cattle** collected at Mpala Research Centre, Laikipia, Kenya. The pipeline detects the muzzle with a YOLO detector (test mAP@0.5 = 0.856), crops it to 300 × 300 px, enhances it with CLAHE and unsharp masking, and maps it to an L2-normalised embedding with an ImageNet-pretrained ResNet50. We treat the task as **re-identification**: every result is measured on animals held completely out of training, under a 70/15/15 split by animal that is verified to have zero identity or image leakage. The best model recognises unseen cows with **90.4 % rank-1 accuracy** (mAP 0.520) among 39 test animals. A controlled ablation shows that, with a frozen backbone, weighted cross-entropy, heavy augmentation and triplet loss do not improve on a plain cross-entropy head; partial fine-tuning of the last ResNet block is what makes the 128-d triplet embedding competitive (+3.0 rank-1 points) and was still improving when our CPU budget ran out. Whole-photo JPEG compression to quality 25 costs only 1.2 rank-1 points. The main open problems are matching from a single enrolment photo (≈ 45 % accuracy) and rejecting unregistered animals (equal-error rate 43 %). All code, outputs and a Streamlit identification app are released with the report.

</section>

::: toc-page

## Contents

- 1\. Introduction
- 2\. Related Work
- 3\. Data Collection and Curation
- 4\. Split Hygiene and Evaluation Protocol
- 5\. Muzzle Detection and Enhancement
- 6\. Models and Training
- 7\. Ablation Results
- 8\. Robustness and Deployment
- 9\. Demonstration Application
- 10\. Discussion and Limitations
- 11\. Conclusion and Future Work
- 12\. Team Contributions
- References
- Appendix A. Reproducibility
- Appendix B. Deviations from the Project Brief
- Appendix C. Hyperparameters

:::

# 1. Introduction

Reliable identification of individual animals underpins disease tracing, breeding records, insurance, and the prevention of theft. The methods in common use all have drawbacks. Ear tags fall out, tear the ear and can be swapped between animals. Hot-iron and freeze branding are painful and can be altered. RFID implants need dedicated readers and can fail or be removed. None of them lets a farmer, veterinarian or ranger confirm an animal's identity from a photograph.

The bovine muzzle offers that possibility. Its skin carries a pattern of raised *beads* separated by *ridges* and grooves. The pattern forms before birth, remains stable throughout the animal's life and differs between individuals, much like a human fingerprint [1]. A close-up photograph taken with an ordinary smartphone is enough to capture it, which makes muzzle-print recognition a cheap and non-invasive biometric.

This project builds and evaluates such a system on photographs of a working herd. We frame the problem as **re-identification (re-ID)** rather than closed-set classification. A deployed system must recognise cows it has never seen in training, after they are enrolled from a few photographs, because new animals are born and bought every season. Every headline number in this report is therefore measured on animals that were held completely out of training.

**Contributions.**

1. **A leakage-free dataset protocol.** A 70/15/15 split by `animal_id`, verified to have zero overlap in identities or image content, reproducible from a script with a fixed seed (§4).
2. **Automated muzzle extraction.** A YOLO detector trained and evaluated on disjoint animals, followed by CLAHE contrast enhancement and unsharp-mask sharpening of the crop (§5).
3. **A controlled ablation** of weighted cross-entropy, heavy augmentation and triplet (FaceNet) loss on ImageNet-pretrained backbones, plus one partial fine-tune, all evaluated by re-ID on unseen animals (§6–7).
4. **A deployment study** of JPEG robustness, inference latency, embedding cluster separation and open-set rejection of unknown animals (§8).
5. **A working application** that registers a new cow from a few photographs and identifies new query images (§9).

# 2. Related Work

**Muzzle-print biometrics.** The muzzle print has been used to identify cattle since Petersen's work on ink nose-prints in the 1920s [1]. Computer-vision approaches first matched hand-crafted local features such as SIFT keypoints on the bead-and-ridge pattern [2]. Kumar et al. [3] replaced these with deep convolutional features and reported large accuracy gains. A recurring weakness in this literature is that data are often split by image rather than by animal, so the same cows appear in training and test sets. This inflates accuracy, and it is the leak our protocol in §4 is designed to prevent.

**Transfer learning.** Networks pretrained on ImageNet [4], such as VGG [5] and ResNet [6], provide generic edge and texture features that transfer well to small specialised datasets. The usual recipe trains a new head on a frozen backbone and then fine-tunes deeper layers at a lower learning rate. Our compute budget dictates exactly this staged approach (§6.1).

**Metric learning for re-identification.** FaceNet [7] learns an embedding in which images of the same identity lie close together, using a triplet loss with a margin. Hermans et al. [8] showed that *batch-hard* mining over P × K batches (P identities, K images each) makes triplet training effective for person re-ID. Because recognition becomes a nearest-neighbour search, new identities can be enrolled without retraining, which is exactly what livestock identification requires.

**Class imbalance.** Weighted cross-entropy scales each class's loss by a weight that falls as the class grows, typically its inverse frequency. Cui et al. [9] proposed weighting by the *effective number of samples*, which tempers the extreme weights that inverse frequency gives to very small classes.

**Image enhancement.** Contrast-limited adaptive histogram equalisation (CLAHE) [10] boosts local contrast without amplifying noise in flat regions. Combined with unsharp masking, it is a standard way to bring out ridge detail in fingerprint images and, by analogy, in muzzle prints.

# 3. Data Collection and Curation

## 3.1 Field protocol

Photographs were taken at **Mpala Research Centre, Laikipia County, Kenya**, in four sessions on 7 November 2026 (morning, afternoon and evening) and 9 November 2026 (morning). Cattle were restrained in a crush or head-gate with a handler present. Two kinds of equipment were used: smartphone rear cameras at full resolution (flash and HDR off, digital zoom no more than 2×), and a camera with a telephoto lens for animals that would not tolerate a close approach. The protocol asked for a frontal view with the muzzle filling at least half the frame, a few additional shots at about ±15°, and 10–20 images per animal. Each animal's existing ear-tag number serves as its ground-truth `animal_id`. Images were uploaded to Roboflow, tagged with the `animal_id` and annotated with a single `muzzle` bounding box.

## 3.2 Ingestion

Roboflow version 2 of the project holds 4,994 images of 244 animals, each carrying exactly one identity tag. The identity is read from the tag, with the filename pattern `cattle_<id>_<n>.jpg` as a fallback. Two ingestion issues were found and fixed:

- **313 photographs uploaded as iPhone HEIC files** had been re-encoded to JPEG by Roboflow. An earlier cloud run restored the `.heic` extension and silently skipped them; our local pipeline keeps the real `.jpg` extension and retains all of them.
- **33 photographs tagged `0656`** are a typo for animal `066`, confirmed by their `cattle_066_<n>` filenames. They were corrected and the correction is logged.

## 3.3 Curation

Following the preprocessing guide, animals with three or fewer images were removed (`L11` and `M6`), and one photograph uploaded under two identities (`073` and `074`) was dropped from both. Automatic quality flags (250 blurry, 27 dark, 24 over-exposed images) were kept for review rather than removed, since the detector and augmentation are expected to cope with realistic field quality. The curated dataset contains **4,986 images of 242 animals**.

## 3.4 Exploratory analysis

| Property | Value |
|---|---|
| Images per animal | 4–63 (median 17, mean 20.6) |
| Imbalance ratio (largest / smallest) | 15.8 |
| Animals with fewer than 10 images | 29 |
| Dominant resolutions | 12.2 MP (phones), 24 MP (6000 × 4000, camera) |
| Smallest image side | 780 px |
| Median muzzle box, share of frame | 21 % |
| Images with no annotated muzzle box | 556 (11 %), across 152 animals |
| Images with a known capture time | 858 (17 %, from camera filenames) |

: Table 1. Dataset summary after curation.

![Figure 1. Number of images per animal (4–63, median 17).](../outputs/week1/figures/01_class_frequencies.png){width=88%}

The median muzzle covers only 21 % of the frame, well below the protocol's target of half, so automatic cropping (§5) is essential. Roboflow strips EXIF metadata, so capture time is known only where the camera's filename encodes it; those 858 images fall into the four sessions listed above, 262 of them taken after 18:00 in fading light. Breed, sex and age were not recorded.

![Figure 2. Annotated muzzle boxes: area as a share of the frame (left), side length in pixels against the 300 px crop size (centre), and position of the box centre (right). Muzzles are centred but usually small in the frame.](../outputs/week1/figures/03_muzzle_box_stats.png){width=88%}

# 4. Split Hygiene and Evaluation Protocol

## 4.1 Animal-level split

All images are partitioned by `animal_id`, so every photograph of a given cow lands in exactly one split. The splitter shuffles the animals with seed 42 and greedily assigns each to whichever split is furthest below its target share of images.

| Split | Animals | Images | Image share | Animal share |
|---|---|---|---|---|
| Train | 169 | 3,477 | 69.7 % | 69.8 % |
| Validation | 34 | 747 | 15.0 % | 14.0 % |
| Test | 39 | 762 | 15.3 % | 16.1 % |

: Table 2. Animal-level split.

The brief specifies a 70/30 train/test split; we follow the preprocessing guide's 70/15/15 instead. The validation animals absorb every design decision (epochs, hyperparameters, preprocessing, model selection and decision thresholds), so the test animals are scored exactly once, by the final models, and the reported test numbers are free of tuning bias.

## 4.2 Verification

The split is checked automatically and every check passes: each of the 4,986 images is assigned exactly once; no `animal_id` is shared between any pair of splits; no two splits contain an identical image (checked by MD5 hash, which also catches duplicates uploaded under different names); and each of the 242 animals lives in exactly one split. The command-line tool `python -m mpala.split_by_animal` regenerates the identical split, and every later stage verifies the MD5 hash of each image against the Week 1 manifest, so all experiments use byte-identical data. DataLoaders use a seeded generator and worker seeding, so shuffling and augmentation are repeatable.

Roboflow's own export split is random by image; under it, **224 of the 242 animals (93 %) would appear in more than one split**. A model evaluated that way can score well simply by recognising near-duplicate photos of animals it has already seen. We therefore pooled the export and re-split it by animal.

## 4.3 Two evaluation tracks

Because the split is by animal, a softmax classifier cannot be scored on validation or test cows: their classes do not exist in its output layer. We therefore measure two things (Figure 3).

- **Closed-set classification (known cows).** Each training animal's images are split 80/20 at image level into *fit* and *holdout*. Classifiers train on *fit*; we report holdout accuracy, top-5 accuracy, class-balanced accuracy and accuracy on the smallest 25 % of classes.
- **Re-identification (unseen cows; the deployment task).** Each model is used as an embedding extractor with L2-normalised outputs. Every query image of a held-out animal is matched by cosine nearest neighbour against that split's remaining images. We report **rank-1** and **rank-5** (the correct cow is the top match, or in the top five), **mAP** (how highly *all* of the cow's other images rank), and **one-shot accuracy** (the gallery holds a single image per cow, mimicking enrolment from one photograph; averaged over 10 random draws).

![Figure 3. Split and evaluation protocol. Validation animals choose the model; test animals are reported once.](figures/split_protocol.png){width=92%}

# 5. Muzzle Detection and Enhancement

The pipeline order is **detect → crop → enhance**: YOLO sees raw pixels, and enhancement is applied only to the muzzle crop, so background texture is never amplified.

## 5.1 YOLO muzzle detector

A YOLOv5-n detector (Ultralytics `yolov5nu`, COCO-pretrained) was trained on the hand-drawn boxes of **training animals only**, at 320 px input with the first 10 backbone layers frozen, using up to six images per training animal and early stopping on the validation animals. A muzzle is a single large object (about 150 px wide even at 320 px input), so this small configuration suffices. Each detection is expanded by 10 %, made square and resized to 300 × 300 px with Lanczos resampling from the full-resolution photograph. When the detector finds nothing, the crop falls back to the hand-drawn box if one exists, and otherwise to the central 60 % of the photograph.

| Split | Images | Muzzle detected | Mean confidence | Median IoU vs hand box | IoU > 0.5 |
|---|---|---|---|---|---|
| Train | 3,477 | 92.4 % | 0.73 | 0.83 | 95.4 % |
| Validation | 747 | 90.5 % | 0.70 | 0.80 | 90.8 % |
| Test | 762 | 91.7 % | 0.73 | 0.74 | 90.2 % |

: Table 3. Detector performance per split.

On the 39 unseen test animals the detector reaches **mAP@0.5 = 0.856** and mAP@0.5:0.95 = 0.405 (precision 0.842, recall 0.845) at 50.8 ms per image on CPU. Across all 4,986 images, **92.0 % of crops come from the detector**, 2.1 % from the hand-drawn-box fallback and 5.9 % from the centre fallback. Of the 556 images that were never annotated, the detector located the muzzle in 261, recovering about half of them automatically. The lower test IoU (0.74 against 0.83 on training animals) is the expected generalisation gap to new animals; the boxes are roughly right but not always tight, as the mAP@0.5:0.95 shows.

![Figure 4. Detected muzzle boxes on unseen test animals.](../outputs/week2/figures/yolo_roi_on_unseen_test_animals.png){width=92%}

## 5.2 CLAHE and unsharp masking

CLAHE runs on the L channel of the LAB colour space (clip limit 2.0, 8 × 8 tiles), followed by an unsharp mask (σ = 1.5, amount 1.0, threshold 2). The parameters were chosen from visual and quantitative sweeps.

| Variant | Median sharpness (Laplacian variance) | Median RMS contrast |
|---|---|---|
| Raw crop | 917 | 0.221 |
| CLAHE only | 2,671 | 0.232 |
| Unsharp mask only | 3,435 | 0.236 |
| **CLAHE + unsharp** | **9,593 (10.5×)** | **0.271 (+23 %)** |

: Table 4. Effect of the enhancement steps on the 300 × 300 crops.

The two steps compound: together they sharpen far more than either alone, and the bead-and-ridge pattern becomes visibly clearer (Figure 5). As §6.2 shows, however, this visual improvement does not translate into better recognition with frozen ImageNet features.

![Figure 5. Four test crops: raw, after CLAHE, after unsharp masking, and after both (left to right).](../outputs/week2/figures/02_preprocessing_before_after.png){width=92%}

Crops are not rotated to a common orientation, because there are no nostril landmarks to align to; ±15° rotation augmentation covers the tilt instead.

# 6. Models and Training

## 6.1 Compute constraint and training strategy

Cloud GPU compute was exhausted after the first week, so all training ran on a laptop CPU (4 physical cores, about 15 GB RAM, no CUDA GPU). We measured throughput before planning the experiments:

| Model | Training | Inference |
|---|---|---|
| ResNet50 at 300 px | 1,340 ms/image (≈ 58 min/epoch) | 300 ms/image |
| ResNet50 at 224 px | 536 ms/image (≈ 23 min/epoch) | 152 ms/image |
| ResNet18 at 224 px | 185 ms/image (≈ 8 min/epoch) | 60 ms/image |

: Table 5. Measured CPU throughput (4 threads, batch 16).

At these speeds, fully fine-tuning ResNet50 at 300 px for the 30–50 epochs suggested by the brief would take 30–48 hours *per run*, and the ablation needs about ten runs. We therefore adopted a **hybrid strategy**:

1. **Heads on cached frozen features.** Each backbone runs once over every crop, for each preprocessing variant, and the features are cached. Every baseline and ablation head then trains on these features in one to two minutes. Heavy augmentation is applied offline: four augmented copies of every *fit* image are passed through the frozen backbone, and each epoch samples one copy per image.
2. **One partial fine-tune.** ResNet50 with only its last block (`layer4`) and the head trainable, at 224 px, with online heavy augmentation and triplet loss, for 10 epochs.

All design choices were made on validation animals, so these limits lower absolute accuracy but do not bias the comparisons between runs.

## 6.2 Transfer-learning baselines

Each baseline trains the head `Linear(2048→512) → BatchNorm → ReLU → Dropout(0.3) → Linear(512→169)` on frozen ImageNet features of the 300 × 300 crops for 50 epochs (batch 64, weight decay 10⁻⁴, 3 warm-up epochs). SGD runs use learning rate 0.05 with cosine decay; the Adam run uses 10⁻³ with reduce-on-plateau. The best epoch is chosen by validation rank-1.

| Run | Best epoch | Holdout acc. | Holdout top-5 | Val rank-1 | Test rank-1 | Test rank-5 | Test mAP | Test one-shot |
|---|---|---|---|---|---|---|---|---|
| ResNet50, enhanced, SGD | 34 | 86.1 % | 94.9 % | 87.0 % | 89.6 % | 95.0 % | 0.482 | 44.3 % |
| ResNet50, enhanced, Adam | 38 | 86.4 % | 94.9 % | 88.9 % | 90.3 % | 94.9 % | 0.479 | 43.9 % |
| VGG16_BN, enhanced, SGD | 44 | 85.3 % | 93.2 % | 87.0 % | 87.9 % | 95.3 % | 0.470 | 43.8 % |
| **ResNet50, raw, SGD** | 35 | **88.6 %** | **95.7 %** | **90.6 %** | **90.4 %** | **95.5 %** | **0.520** | **46.6 %** |

: Table 6. Transfer-learning baselines. Bold marks the best value in each column.

Nearest-neighbour matching on the untrained ImageNet features already reaches 85–90 % test rank-1, but with mAP of only 0.34–0.42. Training the head mainly raises **mAP, by 0.10–0.15**: it pulls *all* of a cow's images together, not just the single closest one. ResNet50 outperforms VGG16_BN by 1.7 rank-1 points, and the choice of optimiser makes almost no difference (within 0.7 points).

**Enhancement hurts frozen features.** Holding everything else fixed, raw crops beat enhanced crops by 2.5 points of holdout accuracy and 0.038 test mAP. ImageNet features were learned on natural-contrast photographs, and the strong contrast boost moves the input away from that distribution. Because the brief makes CLAHE part of the pipeline, the Week 3 ablation keeps the enhanced crops and tests whether fine-tuning can learn to use the extra detail.

![Figure 6. Training and holdout curves of the four baselines over 50 epochs.](../outputs/week2/figures/07_curves_comparison.png){width=92%}

## 6.3 Weighted cross-entropy

Weighted cross-entropy (WCE) multiplies each class's loss by w_c = N / (C · n_c), where n_c is the class's number of *fit* images, N the total and C = 169 the number of classes, normalised to a mean of 1. The resulting weights range from **0.25** (50 images) to **4.2** (3 images), with a median of 0.90. Inverse-square-root and effective-number [9] weightings were computed for comparison; the inverse scheme was used because it gives the strongest correction.

## 6.4 Heavy augmentation

The augmentation pipeline simulates field conditions in a fixed order: resize → camera-level corruptions → CLAHE + unsharp → occlusion → tensor. The corruptions are ±15° rotation, horizontal flip, brightness and contrast jitter, Gaussian blur and salt-and-pepper noise; occlusion is a random black rectangle (blackout mask) simulating mud, feed or a handler's hand. Corruptions come before enhancement because in the field they happen in the camera, and deployment applies the same enhancement to whatever the camera produced.

The **horizontal flip** is required by the brief but deserves caution: a mirrored muzzle print is a pattern no real cow has, so flipping may teach the model that two different prints are the same animal. Because all augmentations were applied together, our ablation cannot isolate the flip's effect; we flag it as a candidate for removal in future work.

![Figure 7. The full augmentation pipeline applied to one crop.](../outputs/week3/figures/03_augmentations_pipeline.png){width=92%}

## 6.5 Triplet loss (FaceNet)

The triplet models replace the classifier with an embedding head, `Linear(2048→512) → BatchNorm → ReLU → Linear(512→128)` followed by L2 normalisation, trained with the triplet loss

$$\mathcal{L} = \sum \big[\,\lVert f(a)-f(p)\rVert_2 - \lVert f(a)-f(n)\rVert_2 + \alpha\,\big]_+,\qquad \alpha = 0.2,$$

using batch-hard mining [8] over batches of **P = 16 animals × K = 4 images**: for each anchor a, the farthest positive p and the closest negative n in the batch.

## 6.6 Partial fine-tuning (run G)

Run G fine-tunes ResNet50's `layer4` together with the 128-d embedding head at 224 px, with online heavy augmentation and batch-hard triplet loss (AdamW, learning rate 3 × 10⁻⁴ for the head and 0.3× for `layer4`, one warm-up epoch then cosine decay, 10 epochs). The head is warm-started from the frozen-feature triplet head (run E). Training took **3.8 hours** (about 23 minutes per epoch) and saved a checkpoint every epoch.

# 7. Ablation Results

All seven runs use ResNet50 on enhanced crops; runs A–F train heads on frozen 300 px features for the same number of epochs, and run G fine-tunes at 224 px. Each run's best epoch is chosen by validation rank-1, and the test animals are scored once.

| Run | Loss | Aug. | Holdout acc. | Balanced acc. | Smallest-25 % | Val rank-1 | Test rank-1 | Test rank-5 | Test mAP | Test one-shot |
|---|---|---|---|---|---|---|---|---|---|---|
| A | CE | – | **86.7 %** | 88.0 % | 89.7 % | 87.8 % | **90.0 %** | **95.3 %** | **0.480** | **44.9 %** |
| B | WCE | – | 86.1 % | 87.6 % | 89.7 % | 87.1 % | 89.5 % | 94.9 % | 0.473 | 44.5 % |
| C | CE | ✓ | 85.1 % | 87.5 % | 93.1 % | **88.0 %** | 88.1 % | 94.8 % | 0.456 | 41.9 % |
| D | WCE | ✓ | 85.9 % | **88.1 %** | **94.3 %** | 87.4 % | 87.4 % | 93.8 % | 0.460 | 42.8 % |
| E | Triplet | ✓ | 69.3 %\* | 76.3 % | 89.7 % | 84.7 % | 81.9 % | 91.9 % | 0.444 | 41.5 % |
| F | Triplet | – | 67.2 %\* | 73.6 % | 81.6 % | 83.0 % | 84.4 % | 92.9 % | 0.428 | 39.2 % |
| G | Triplet, fine-tuned | ✓ | 76.9 %\* | 82.4 % | **94.3 %** | 84.9 % | 84.9 % | 94.1 % | 0.466 | 43.6 % |

: Table 7. Ablation of loss, augmentation and fine-tuning. \*Triplet models have no softmax layer; their closed-set accuracy is nearest-class-mean accuracy.

**How large is a real difference?** One point of holdout accuracy is about 7 images, and one point of validation or test rank-1 is 7–8 queries. The smallest-25 % column covers only 87 images, so each image there is worth 1.15 points. These are single-seed runs, so differences below 1–2 points should be read as ties.

![Figure 8. Ablation summary: closed-set and re-identification metrics per run.](../outputs/week3/figures/05_ablation_bars.png){width=95%}

**Weighted cross-entropy (A→B, C→D).** WCE changes nothing meaningful: −0.6 holdout and −0.5 test rank-1 without augmentation, and +0.8 holdout but −0.7 test rank-1 with it. With a median of 17 images per animal, imbalance is not what limits accuracy. WCE also corrects only the classifier's bias toward large classes, and re-identification of unseen cows does not use the classifier at all.

**Heavy augmentation (A→C, B→D, F→E).** Augmentation is the only factor that consistently helps the smallest classes (+3.4 and +4.6 points, i.e. 3–4 images), but it costs about 2 points of test rank-1 for the cross-entropy heads. For the triplet head it improves closed-set and validation metrics but lowers test rank-1 by 2.5 points. The augmented copies pass through a *frozen* backbone, which cannot learn to ignore rotation, blur or occlusion; the head simply sees noisier features. Augmentation can teach invariance only when the layers producing the features are trained.

**Triplet loss versus cross-entropy (A vs F, C vs E).** On frozen features the 128-d triplet heads are the weakest option, 5.6–6.2 points of test rank-1 below the cross-entropy heads. Compressing 2,048-d features to 128 dimensions using only pairwise comparisons gives less signal than a 169-way classifier, whose penultimate layer turns out to be a strong embedding in its own right.

**Partial fine-tuning (E→G).** Training `layer4` is what makes the triplet embedding work: +7.6 holdout, +6.1 balanced accuracy, **+3.0 test rank-1, +0.023 mAP and +2.1 one-shot** over run E, and the best smallest-class accuracy of any run. Validation rank-1 dropped from 83.3 % to 76.8 % in the first epoch as unfreezing disturbed the pretrained features, then climbed steadily to **84.9 % at the final epoch** while the share of margin-violating triplets fell from 97 % to 73 % (Figure 9). The best epoch was the last one and the curve had not flattened, so **G is under-trained**; this is the clearest cost of the CPU constraint.

![Figure 9. Training curves of all ablation runs, including the fine-tune (G).](../outputs/week3/figures/07_training_curves_all.png){width=95%}

**Model selection.** Two models were carried forward, both chosen on validation animals only. `best_overall` is **run C** (highest validation rank-1, 88.0 %); on test it scores 88.1 %, two points below run A. Reporting A instead because it scored better on test would amount to tuning on the test set. `embedding_128d` is **run G**, the best 128-d model on validation, used for the robustness and t-SNE experiments. Across both weeks, the plain cross-entropy head on **raw** crops (Table 6) remains the strongest model overall.

# 8. Robustness and Deployment

## 8.1 JPEG compression

Field photographs are often compressed by phones or messaging apps before they reach the system. We re-encoded test images with Pillow's baseline JPEG encoder (8 × 8 DCT) at quality 100, 50 and 25, plus a quality-10 stress tier, either **after cropping** (the 300 × 300 crop is compressed) or **before cropping** (the whole photograph is compressed, then detected and cropped). *Cross rank-1* matches compressed queries against an uncompressed gallery, which is the realistic case of new photos checked against an existing register.

| Compressed | Quality | Mean size | Rank-1 | mAP | Cross rank-1 | Holdout acc. (C) |
|---|---|---|---|---|---|---|
| Crop | original | 37 kB | 84.9 % | 0.466 | – | 85.1 % |
| Crop | 100 | 63 kB | 85.7 % | 0.469 | 85.7 % | 85.4 % |
| Crop | 50 | 10.5 kB | 83.7 % | 0.455 | 79.8 % | 73.7 % |
| Crop | 25 | 6.8 kB | 79.8 % | 0.422 | 62.2 % | 51.7 % |
| Crop | 10 | 3.9 kB | 72.3 % | 0.322 | 23.4 % | 11.3 % |
| Whole photo | 100 | 3.9 MB | 84.9 % | 0.465 | 84.5 % | – |
| Whole photo | 50 | 916 kB | 83.9 % | 0.465 | 84.3 % | – |
| Whole photo | 25 | 556 kB | 83.7 % | 0.468 | 82.5 % | – |

: Table 8. Re-identification of the 39 test animals (model G) and closed-set holdout accuracy (model C) under JPEG compression.

**Compressing the whole photograph is nearly harmless.** At quality 25 the file shrinks about 7× and rank-1 falls by only 1.2 points; the detector still finds 91 % of muzzles, with a median IoU of 0.98 against its boxes on the original photos. Each 300 × 300 crop is resampled from many compressed pixels, which averages out the 8 × 8 block artefacts. **Compressing the small crop hurts**: at quality 25, rank-1 falls 5.1 points, matching against an uncompressed gallery falls 22.7 points, and the closed-set classifier collapses from 85 % to 52 % (11 % at quality 10). The practical rule is that photographs may be compressed in transit, but crops should be cut from the photograph, and the register and the queries should be of similar quality.

![Figure 10. Re-identification accuracy against JPEG quality, for crop-level and whole-photo compression.](../outputs/week4/figures/01_jpeg_reid_vs_quality.png){width=90%}

## 8.2 Inference latency

The brief asks for latency on CPU and GPU. No GPU was available for this project, so only CPU figures exist. The automated latency run in the Week 4 notebook was executed while other processes competed for the processor, and its figures are internally inconsistent (the same ResNet50 backbone measured 2,812 ms per image alone but 279 ms inside the end-to-end pipeline); we therefore do not report them. Measured on an idle machine (4 threads, batch 16), **ResNet50 inference takes 300 ms per image at 300 px and 152 ms at 224 px**, and the YOLO detector takes **51 ms per image** at 320 px (Table 5, §5.1). A complete identification on CPU (decode, detect, crop, enhance, embed, match) is therefore well under a second excluding JPEG decoding of the full-resolution photograph, which is fast enough for interactive use in the field.

## 8.3 Embedding visualisation (t-SNE)

We projected the embeddings of the validation and test animals to two dimensions with t-SNE [11] and measured cluster separation with the cosine silhouette score [12] by animal, which ranges from −1 (wrongly clustered) to +1 (perfectly separated).

| Embedding space | Test silhouette | Val silhouette | Test rank-1 |
|---|---|---|---|
| ImageNet ResNet50 features (2,048-d) | −0.064 | −0.037 | 85.3 % |
| Model G (128-d, fine-tuned triplet) | **+0.076** | **+0.115** | 84.9 % |

: Table 9. Cluster separation of unseen animals.

The raw ImageNet features do not form identity clusters at all (negative silhouette), even though their nearest neighbours are often correct. The learned 128-d embedding turns this into positive, visible clusters (Figure 11), but they remain weak and overlapping, consistent with the modest mAP and the open-set results below.

![Figure 11. t-SNE of the 762 images of the 39 test animals, coloured by animal: ImageNet features (left) and the learned 128-d embedding (right). Crosses mark the 115 images whose nearest neighbour is a different cow.](../outputs/week4/figures/06_tsne_test_imagenet_vs_learned.png){width=95%}

## 8.4 Open-set identification

A deployed system must also say *"this cow is not registered"*. Each animal was registered from three photographs (its template is their mean embedding), and a query is accepted if its best cosine similarity exceeds a threshold. The threshold was set on the validation animals at the **equal-error rate** (where the genuine-reject rate equals the impostor-accept rate) and then applied unchanged to the test animals.

| | Threshold | Closed-set top-1 | True-accept rate | False-accept rate |
|---|---|---|---|---|
| Validation (threshold chosen) | 0.886 | 57.1 % | 50.0 % | 42.9 % |
| Test (reported) | 0.886 | 57.5 % | **47.4 %** | **40.2 %** |

: Table 10. Open-set identification with three enrolment photographs per cow (model G).

Open-set rejection is the system's weakest point. Similarities of correct and incorrect matches overlap heavily (both mostly 0.85–0.95, Figure 12), so no single threshold separates them well: at the equal-error point, about half of genuine queries are rejected and 40 % of impostors are accepted. Even without a threshold, matching against three-photo templates gives 57.5 % top-1, well below the 84.9 % rank-1 obtained when every other image of the cow is in the gallery.

![Figure 12. Similarity scores of genuine and impostor queries with the validation-chosen threshold.](../outputs/week4/figures/09_open_set_scores.png){width=90%}

# 9. Demonstration Application

**Notebook demonstration.** The Week 4 notebook registers 38 test cows from three raw photographs each and holds one cow (M124) back as an *unknown* animal. Of the 37 queries from registered cows, **22 were identified correctly (59 %)**, 9 were rejected as unknown and 6 were assigned to the wrong cow. Of the 18 queries from the unregistered cow, 1 was rejected and 17 were wrongly accepted, 16 of them as the same animal (M77). This illustrates the open-set weakness of §8.4 concretely: an unregistered cow that resembles a registered one is consistently confused with it.

**Streamlit application.** `app/streamlit_app.py` wraps the complete pipeline in a web interface. A user can upload a muzzle photograph and see the detected box, the crop used for matching, the verdict and the five closest registered cows with their similarities; register a new cow from several photographs; correct a wrong answer by adding the photo to the right cow; and manage the herd register, which is stored on disk and survives restarts. The decision threshold defaults to the validation-chosen value and can be adjusted. The app is started with `uv run streamlit run app/streamlit_app.py`.

![Figure 13. Notebook demonstration: query photographs of a registered cow and the system's answers.](../outputs/week4/figures/10_demo_registered_cow.png){width=95%}

# 10. Discussion and Limitations

**What worked.** The data protocol is the project's strongest element: identities are verifiably disjoint across splits, every result is reproducible from scripts, and every design decision was taken on validation animals. The automated detector recovers the muzzle in over 90 % of photographs of unseen animals, including half of those nobody annotated. A frozen ImageNet ResNet50 with a trained head recognises about 90 % of unseen cows at rank-1 among 39 candidates, and whole-photo compression barely affects it.

**What did not work, and why.** Weighted cross-entropy, offline heavy augmentation and triplet loss all failed to beat a plain cross-entropy head when the backbone was frozen. Each of these techniques changes what the network *learns*, and a frozen backbone limits how much can be learned. The one experiment that trained backbone layers (run G) produced the largest gain of the ablation and was still improving when it stopped. CLAHE and unsharp masking make the muzzle pattern visibly clearer yet reduce accuracy with ImageNet features, which we attribute to the shift away from natural-image statistics.

**Threats to validity.**

- *Small, homogeneous test set.* Rank-1 among 39 test animals is an easier task than identification within a herd of hundreds, where look-alikes are more frequent.
- *Session effects.* Each cow was photographed within one or two short sessions, so query and gallery images of the same animal often share lighting, angle and dirt. This likely flatters rank-1; accuracy on photographs taken months apart is unknown.
- *Single seed.* All runs used seed 42; differences under 1–2 points are within run-to-run noise.
- *Identity labels.* Tags `MM105` (7 November) and `M105` (9 November) are treated as different animals because nothing shows they are the same; if they are, one identity is split in two.
- *Compute.* The fine-tune ran at 224 px instead of 300 px, trained only `layer4`, and stopped after 10 epochs; no GPU latency was measured; Wide ResNet50 was not trained.

**Deployment readiness.** The system is ready as an *assistive* tool that proposes likely identities for a human to confirm, especially when each cow is registered with several photographs. It is not yet reliable enough for unattended verification, because one-shot accuracy (≈ 45 %) and open-set rejection (equal-error rate 43 %) are too low.

# 11. Conclusion and Future Work

We built an end-to-end, leakage-free muzzle-print identification pipeline for cattle and evaluated it honestly on animals never seen in training. It detects the muzzle automatically, recognises about 90 % of unseen cows at rank-1, and tolerates heavy whole-photo compression. Our ablation shows that under a frozen-backbone regime the choice of loss and augmentation matters little, and that the decisive factor is training the backbone itself.

The most promising next steps are:

1. **Full fine-tuning on a GPU** at 300 px for 30–50 epochs, which our results suggest would raise both closed-set and re-ID accuracy, and would let augmentation and CLAHE contribute.
2. **Margin-based classification losses** such as ArcFace or CosFace, which combine the stability of cross-entropy with the compact embeddings needed for open-set rejection.
3. **Longitudinal data**: photographing the same animals weeks or months apart, to measure and improve robustness to time.
4. **Removing horizontal flipping** and testing its effect in isolation.
5. **Multi-photo enrolment and quality checks** at capture time, rejecting blurry or off-angle photos before they reach the register.
6. **On-device inference** with a smaller backbone (ResNet18 runs about 2.5× faster than ResNet50 on our CPU) for offline use in the field.

# 12. Team Contributions

The project brief divides the work between two roles. The table below records each member's area of responsibility. All experiments were run on a single shared machine, and both members worked on the analysis, the ablation design, the report and the demonstration application together.

| Week | Lesala | Calvin Gacheru |
|---|---|---|
| 1 | Field data-collection protocol; metadata parsing (`animal_id`, capture time, source format); quality filtering and curation | PyTorch `Dataset` and DataLoaders; animal-level 70/15/15 splitter with leakage verification |
| 2 | CLAHE + unsharp-mask preprocessing module and parameter sweeps; preprocessing ablation (raw vs enhanced) | YOLO muzzle detector, cropping to 300 × 300; ResNet50 and VGG16_BN baselines with SGD/Adam and LR decay |
| 3 | Weighted cross-entropy and class-weight vectors; per-class and imbalance metrics | Heavy augmentation pipeline; triplet loss (FaceNet) with P × K sampling; partial fine-tune (run G) |
| 4 | JPEG robustness experiments (crop-level and whole-photo, quality 100/50/25/10) | CPU latency benchmarks; t-SNE and cluster-separation analysis; open-set threshold |
| Shared | EDA, ablation design and interpretation, final report, Streamlit application | EDA, ablation design and interpretation, final report, Streamlit application |

: Table 11. Division of work.

The detailed record, with a sign-off by both members, is in `docs/TEAM_CONTRIBUTIONS.md`.

# References

[1] W. E. Petersen, "The identification of the bovine by means of nose-prints," *Journal of Dairy Science*, vol. 5, no. 3, pp. 249–258, 1922.

[2] A. I. Awad, H. M. Zawbaa, H. A. Mahmoud, E. H. H. Abdel Nabi, R. H. Fayed and A. E. Hassanien, "A robust cattle identification scheme using muzzle print images," in *Proc. Federated Conference on Computer Science and Information Systems (FedCSIS)*, 2013, pp. 529–534.

[3] S. Kumar, A. Pandey, K. S. R. Satwik, S. Kumar, S. K. Singh, A. K. Singh and A. Mohan, "Deep learning framework for recognition of cattle using muzzle point image pattern," *Measurement*, vol. 116, pp. 1–17, 2018.

[4] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in *Proc. IEEE CVPR*, 2009, pp. 248–255.

[5] K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in *Proc. ICLR*, 2015.

[6] K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE CVPR*, 2016, pp. 770–778.

[7] F. Schroff, D. Kalenichenko and J. Philbin, "FaceNet: A unified embedding for face recognition and clustering," in *Proc. IEEE CVPR*, 2015, pp. 815–823.

[8] A. Hermans, L. Beyer and B. Leibe, "In defense of the triplet loss for person re-identification," arXiv:1703.07737, 2017.

[9] Y. Cui, M. Jia, T.-Y. Lin, Y. Song and S. Belongie, "Class-balanced loss based on effective number of samples," in *Proc. IEEE CVPR*, 2019, pp. 9268–9277.

[10] K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. Academic Press, 1994, pp. 474–485.

[11] L. van der Maaten and G. Hinton, "Visualizing data using t-SNE," *Journal of Machine Learning Research*, vol. 9, pp. 2579–2605, 2008.

[12] P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis," *Journal of Computational and Applied Mathematics*, vol. 20, pp. 53–65, 1987.

[13] G. Jocher *et al.*, "Ultralytics YOLO," GitHub repository, https://github.com/ultralytics/ultralytics.

# Appendix A. Reproducibility

The full pipeline runs on a CPU-only machine. The environment is pinned with `uv` (Python 3.11, CPU PyTorch).

```bash
git clone https://github.com/Calvin-Gacheru/Mpala-Cow-Muzzle-Identification
cd Mpala-Cow-Muzzle-Identification
uv sync                                  # create the environment from uv.lock
cp .env.example .env                     # then set ROBOFLOW_API_KEY
for w in 1 2 3 4; do
  nb=$(ls Week${w}_*.ipynb)
  uv run jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.kernel_name=mpala --ExecutePreprocessor.timeout=-1 "$nb"
done
uv run streamlit run app/streamlit_app.py   # demonstration app
```

| Week | Notebook | Approximate CPU time |
|---|---|---|
| 1 | `Week1_Data_EDA_and_Split.ipynb` | 4 min (plus the one-time dataset download) |
| 2 | `Week2_Preprocessing_YOLO_Baselines.ipynb` | several hours (detector training, cropping, feature extraction) |
| 3 | `Week3_Imbalance_Augmentation_Triplet.ipynb` | about 5 h, of which 3.8 h is the fine-tune |
| 4 | `Week4_Robustness_Latency_Demo.ipynb` | ≈ 1.5 h |

Seed 42 is used throughout, every stage verifies image MD5 hashes against the Week 1 manifest, and every long-running step resumes from its last checkpoint. Notebooks are generated from `scripts/build_weekN.py`. Full code documentation is in `docs/CODE_DOCUMENTATION.md`.

# Appendix B. Deviations from the Project Brief

| Brief | This project | Reason |
|---|---|---|
| 70/30 train/test split | 70/15/15 train/val/test, by animal | Model selection on validation animals keeps the test set untouched (preprocessing guide) |
| Fine-tune for 30–50 epochs | Heads on cached frozen features (50 epochs) plus one partial fine-tune of `layer4` (10 epochs) | No GPU; full fine-tuning would take 30–48 h per run |
| 300 × 300 input | 300 px for frozen-feature heads; 224 px for the fine-tune | 2.5× faster training on CPU |
| YOLO v5/v7 | YOLOv5-n (Ultralytics), 320 px, frozen backbone | One large object per image; CPU training budget |
| Wide ResNet50 | Not trained | Compute budget |
| CPU vs GPU latency | CPU only | No GPU available |
| Align crops horizontally | No rotation alignment; ±15° rotation augmentation instead | No nostril landmarks to align to |

: Table 12. Deviations from the brief and their justification.

# Appendix C. Hyperparameters

| Component | Setting |
|---|---|
| Detector | YOLOv5-n (`yolov5nu`), COCO-pretrained, 320 px, first 10 layers frozen, ≤ 6 images per train animal, ≤ 20 epochs with early stopping, confidence 0.25 |
| Crop | Highest-confidence box, +10 % padding, squared, Lanczos resize to 300 × 300 |
| CLAHE | LAB L channel, clip limit 2.0, 8 × 8 tiles |
| Unsharp mask | σ = 1.5, amount 1.0, threshold 2 |
| Classifier head | Linear(2048→512) → BN → ReLU → Dropout(0.3) → Linear(512→169) |
| Embedding head | Linear(2048→512) → BN → ReLU → Linear(512→128) → L2 normalisation |
| Head training | 50 epochs, batch 64, weight decay 10⁻⁴, 3 warm-up epochs; SGD lr 0.05 + cosine, or Adam lr 10⁻³ |
| Triplet heads | Adam lr 10⁻³ + cosine; batch-hard, margin 0.2, P × K = 16 × 4 |
| WCE | Inverse frequency N / (C · n_c), normalised to mean 1 |
| Offline augmentation | 4 augmented copies per fit image; one sampled per epoch |
| Fine-tune (G) | `layer4` + embedding head, 224 px, AdamW lr 3 × 10⁻⁴ (backbone 0.3×), 1 warm-up epoch + cosine, 10 epochs, online augmentation |
| Open-set threshold | Equal-error rate on validation animals, 3 enrolment photos per cow |
| Seed | 42 everywhere |

: Table 13. Hyperparameters.
