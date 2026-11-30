## Week 2 findings

**YOLO muzzle detector** (trained on train animals, epoch chosen on val, scored once on the 39 test animals)
- Test: **mAP@0.5 = 0.856**, mAP@0.5:0.95 = 0.405, precision 0.842, recall 0.845, 50.8 ms/image on CPU at 320 px.
- Detection rate and agreement with the hand-drawn boxes:

  | Split | Images | YOLO detected | Median IoU | IoU > 0.5 |
  |---|---|---|---|---|
  | train | 3,477 | 92.4 % | 0.83 | 95.4 % |
  | val | 747 | 90.5 % | 0.80 | 90.8 % |
  | test | 762 | 91.7 % | 0.74 | 90.2 % |

- Crop sources over all 4,986 images: **YOLO 4,589 (92.0 %)**, hand-drawn box 103 (2.1 %), centre of the photo 294 (5.9 %).
- Of the 556 images with no hand-drawn box, YOLO found the muzzle in 261.

**CLAHE + unsharp mask** (clip limit 2.0, 8 × 8 tiles; σ = 1.5, amount 1.0, threshold 2)
- Median sharpness rises from 917 to 9,593 (10.5×) and RMS contrast from 0.221 to 0.271 (+23 %). Neither step alone comes close: CLAHE gives 2,671 and unsharp alone 3,435.

**Baselines** (heads on frozen ImageNet features, 50 epochs, cosine LR decay, best epoch by val rank-1)

| Run | Holdout acc | Val rank-1 | Test rank-1 | Test mAP | Test one-shot |
|---|---|---|---|---|---|
| ResNet50, enhanced, SGD | 86.1 % | 87.0 % | 89.6 % | 0.482 | 44.3 % |
| ResNet50, enhanced, Adam | 86.4 % | 88.9 % | 90.3 % | 0.479 | 43.9 % |
| VGG16_BN, enhanced, SGD | 85.3 % | 87.0 % | 87.9 % | 0.470 | 43.8 % |
| **ResNet50, raw, SGD** | **88.6 %** | **90.6 %** | **90.4 %** | **0.520** | **46.6 %** |

- ResNet50 beats VGG16_BN (+1.7 points test rank-1). SGD and Adam are within 1 point of each other.
- **Enhancement does not help frozen ImageNet features:** raw crops beat enhanced crops by 2.5 points of holdout accuracy and 0.038 test mAP. The enhanced images move away from the natural-image statistics the backbone was trained on. Week 3 keeps the enhanced crops because the brief makes CLAHE part of the pipeline, and tests whether fine-tuning can use the extra detail.
- Training a head on top of raw ImageNet features mostly improves **mAP (+0.10 to +0.15)**. Test rank-1 is about 90 %, but one-shot accuracy (one registration photo per cow) is only about 45 %.
