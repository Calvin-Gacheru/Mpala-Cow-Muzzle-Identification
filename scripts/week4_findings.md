## Week 4 findings

**JPEG robustness** (Pillow baseline JPEG). Re-ID results are for the 128-d model G on the 39 test animals. Holdout accuracy is for model C.

| Compressed | Quality | Size | Rank-1 | mAP | Cross rank-1† | Holdout acc (C) |
|---|---|---|---|---|---|---|
| crop | original | 37 kB | 84.9 % | 0.466 | — | 85.1 % |
| crop | Q100 | 63 kB | 85.7 % | 0.469 | 85.7 % | 85.4 % |
| crop | Q50 | 10.5 kB | 83.7 % | 0.455 | 79.8 % | 73.7 % |
| crop | Q25 | 6.8 kB | 79.8 % | 0.422 | 62.2 % | 51.7 % |
| crop | Q10 | 3.9 kB | 72.3 % | 0.322 | 23.4 % | 11.3 % |
| whole photo | Q100 | 3.9 MB | 84.9 % | 0.465 | 84.5 % | — |
| whole photo | Q50 | 916 kB | 83.9 % | 0.465 | 84.3 % | — |
| whole photo | Q25 | 556 kB | 83.7 % | 0.468 | 82.5 % | — |

† Queries at this quality matched against a gallery at original quality.

- **Compressing the whole photo is harmless.** At Q25 the photo shrinks about 7× and rank-1 drops by only 1.2 points; YOLO still finds 91 % of muzzles. Each 300 × 300 crop then comes from many compressed pixels, which averages out the block artefacts.
- **Compressing the small crop hurts.** At Q25 rank-1 drops 5.1 points, and matching against an uncompressed gallery drops 22.7 points. The closed-set classifier collapses: holdout accuracy falls from 85 % to 52 % at Q25 and 11 % at Q10.
- Practical rule: phones and messaging apps may compress the *photo*, but the registered gallery and the queries should be cropped from photos of similar quality.

**Latency.** The tables above were measured while other programs competed for the CPU, which makes them inconsistent: model C alone shows 2,812 ms/image at batch 1, yet the same backbone runs in 279 ms inside the end-to-end pipeline. **They are not reliable and are not used in the report.** No GPU was available, so the GPU columns are empty. An earlier measurement on an idle machine gives 300 ms/image for ResNet50 at 300 px and 152 ms at 224 px (4 threads, batch 16).

**t-SNE and cluster separation** (cosine silhouette, by animal)
- ImageNet features (2048-d): −0.064 on test, −0.037 on val, so animals do not form clusters.
- Model G (128-d): **+0.076 on test, +0.115 on val**. Clusters exist, but they are weak and overlap.

**Open-set identification** (each cow registered from 3 photos; threshold chosen at the val equal-error rate)
- Threshold 0.886 cosine similarity; the val equal-error rate is **42.9 %**.
- Test: **true-accept rate 47.4 %**, **false-accept rate 40.2 %**. Closed-set top-1 against the 3-photo templates is 57.5 %.
- Correct and wrong matches have overlapping similarity scores (both mostly 0.85–0.95), so no single threshold separates them well. Rejecting unknown cows is the system's weakest point.

**Demo** (38 test cows registered from 3 raw photos each, cow M124 kept back as unknown)
- 37 queries of registered cows: **22 correct (59 %)**, 9 rejected as unknown, 6 named as the wrong cow.
- 18 queries of the unknown cow M124: 1 rejected, **17 wrongly accepted** (16 as M77).
