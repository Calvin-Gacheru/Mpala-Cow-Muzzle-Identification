## Week 3 findings

All runs use ResNet50 on enhanced crops and pick their best epoch by val rank-1. Test animals were scored once.

| Run | Holdout acc | Smallest-25 % acc | Val rank-1 | Test rank-1 | Test mAP | Test one-shot |
|---|---|---|---|---|---|---|
| A: CE | **86.7 %** | 89.7 % | 87.8 % | **90.0 %** | **0.480** | **44.9 %** |
| B: WCE | 86.1 % | 89.7 % | 87.1 % | 89.5 % | 0.473 | 44.5 % |
| C: CE + aug | 85.1 % | 93.1 % | **88.0 %** | 88.1 % | 0.456 | 41.9 % |
| D: WCE + aug | 85.9 % | **94.3 %** | 87.4 % | 87.4 % | 0.460 | 42.8 % |
| E: triplet + aug | 69.3 %* | 89.7 % | 84.7 % | 81.9 % | 0.444 | 41.5 % |
| F: triplet | 67.2 %* | 81.6 % | 83.0 % | 84.4 % | 0.428 | 39.2 % |
| G: triplet + aug, fine-tuned `layer4` | 76.9 %* | **94.3 %** | 84.9 % | 84.9 % | 0.466 | 43.6 % |

\* nearest-class-mean accuracy: triplet models have no softmax layer.

**Scale of differences.** 1 point is about 7 holdout images, or 7–8 val/test queries. The smallest-25 % column covers only 87 images, so each image there is 1.15 points. These are single-seed runs, so gaps under 1–2 points are ties.

- **WCE** (inverse-frequency weights from 0.25 to 4.2, median 0.90) changes nothing meaningful: A→B is −0.5 test rank-1, and C→D is −0.7. With a median of 17 images per cow and an imbalance ratio of 15.8, imbalance is not what limits accuracy.
- **Heavy augmentation** helps only the smallest classes (+3.4 and +4.6 points, i.e. 3–4 images) and costs about 2 points of test rank-1. The augmented copies pass through a *frozen* backbone, which cannot learn to ignore rotation, blur or blackout.
- **Triplet loss on frozen features** is the weakest option: 5.6–6.2 points of test rank-1 below the CE heads.
- **Partial fine-tuning (G)** is what makes triplet loss work. Against E it adds +7.6 holdout/NCM, +3.0 test rank-1, +0.023 mAP and +2.1 one-shot. Training took 3.8 h on CPU (10 epochs of about 23 min). Val rank-1 fell from 83.3 % to 76.8 % in the first epoch, when `layer4` was unfrozen, then climbed to 84.9 % at the last epoch, still rising. **G is under-trained**, which is the clearest cost of training on CPU.
- **No technique beats a plain CE head** in this setting. Week 2's head on raw crops (test rank-1 90.4 %, mAP 0.520) remains the best model overall.
- **Selected models, chosen on val only:** `best_overall` = C (val rank-1 88.0 %), and `embedding_128d` = G (84.9 %). C scores 2 points below A on test. Reporting A because of that would amount to tuning on test.
