# Team Contributions

**Project:** MPALA: Muzzle Pattern Analysis and Livestock Authentication
**Course:** DSA4050A Deep Learning for Computer Vision, USIU-Africa · Lecturer: Dr. Edward Ombui
**Team:** Lesala · Calvin Gacheru

## How the work was organised

The project brief divides the work between two roles, Student A and Student B, over four weeks. We kept that division as the allocation of **responsibility**: each member led the design, implementation and write-up of their components. In practice the team worked side by side on **one shared computer**, so every notebook was run, debugged and reviewed by both members together, and the cross-cutting work (exploratory analysis, interpreting the ablation, the final report and the demonstration app) was done jointly.

| Role in the brief | Member |
|---|---|
| Student A | Lesala |
| Student B | Calvin Gacheru |

## Responsibilities by week

### Week 1: Field protocol, ingestion and split

| Lesala | Calvin Gacheru |
|---|---|
| Field data-collection protocol (equipment, capture setup, lighting, identity and annotation rules) | Custom PyTorch `MuzzleDataset` over per-animal folders and seeded DataLoaders |
| Metadata parsing: `animal_id` from tags and filenames, capture time, upload format | Animal-level 70/15/15 splitter (`split_by_animal`) with automated leakage verification and a CLI |
| Quality filtering and curation (minimum images per animal, duplicate removal, quality flags) | MD5-based reproducibility checks between weeks |

### Week 2: Preprocessing, detection and baselines

| Lesala | Calvin Gacheru |
|---|---|
| CLAHE + unsharp-mask preprocessing module (`muzzle_preprocess`) | YOLO muzzle detector trained on train animals; detection quality analysis |
| Parameter sweeps, sharpness and contrast metrics | Square cropping to 300 × 300 with fallbacks (`muzzle_roi`) |
| Preprocessing ablation: raw vs enhanced crops | ResNet50 and VGG16_BN transfer-learning baselines, SGD/Adam with LR decay, feature caching |

### Week 3: Imbalance, augmentation and metric learning

| Lesala | Calvin Gacheru |
|---|---|
| Weighted cross-entropy: weight-vector schemes and calculation (`muzzle_imbalance`) | Heavy augmentation pipeline (`muzzle_augment`) |
| Per-class and imbalance metrics (balanced and smallest-class accuracy) | Triplet loss (FaceNet), batch-hard mining, P × K sampler (`muzzle_metric`) |
| | Partial fine-tune of ResNet50 `layer4` with triplet loss (run G) |

### Week 4: Robustness and deployment

| Lesala | Calvin Gacheru |
|---|---|
| JPEG robustness experiments: crop-level and whole-photo compression at quality 100 / 50 / 25 / 10 | CPU latency benchmarking |
| | t-SNE of the 128-d embeddings and cluster-separation (silhouette) analysis |
| | Open-set threshold selection and the register/identify demonstration |

### Shared work

- Exploratory data analysis (images per animal, resolution, muzzle size, capture sessions)
- Design of the evaluation protocol and the ablation
- Interpretation of all results
- Final report and code documentation
- Streamlit identification app (`app/streamlit_app.py`)

## Sign-off

Both members have reviewed this record and agree that it reflects the division of work.

| Member | Signature | Date |
|---|---|---|
| Lesala | | |
| Calvin Gacheru | | |
