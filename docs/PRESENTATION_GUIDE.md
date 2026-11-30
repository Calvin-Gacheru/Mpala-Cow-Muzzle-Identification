# Presentation Guide

Run sheet, script and Q&A preparation for presenting MPALA in class with the Streamlit app.

## Before you start (5 minutes before)

1. Close Jupyter kernels and other heavy apps; pause OneDrive sync.
2. Start the presentation:
   ```bash
   cd "Mpala Project"
   uv run streamlit run app/presentation.py
   ```
3. Click through every page once, so models and images are loaded and cached. The **live demo page takes 10–20 s the first time**; open it before you begin.
4. Browser full screen (F11), zoom to about 110 %. Collapse the sidebar on content pages if the screen is small; use the arrow at the top left to reopen it.
5. Open the folder `~/mpala_data/demo_queries/` so you can drag photos into the demo.

## Run sheet (about 12 minutes + questions)

| # | Page | Time | Rubric | What to do |
|---|---|---|---|---|
| 1 | MPALA | 1 min | — | State the problem and the five headline numbers |
| 2 | The pipeline | 1 min | — | Detect → crop → enhance → embed → match; why matching beats classifying |
| 3 | Data | 1.5 min | Field capture (10) | Protocol, HEIC recovery, `0656` typo, small muzzles |
| 4 | Split hygiene | 1.5 min | Split hygiene (15) | **Click "Verify the split now"** live |
| 5 | Detection & enhancement | 1.5 min | CLAHE + YOLO (20) | Move the CLAHE sliders; reveal that enhancement hurts frozen features |
| 6 | Models & ablation | 2 min | Fine-tuning + WCE/aug/triplet (25) | Toggle the metric radio; run G's curve still rising |
| 7 | Robustness | 1.5 min | JPEG, latency, t-SNE (15) | Drag JPEG quality to 5; t-SNE before/after |
| 8 | Where it fails | 1 min | — | Open-set weakness, threats to validity |
| 9 | Conclusion & team | 0.5 min | A/B division (15) | Take-aways, next steps, team table |
| 10 | Identify a cow | 1.5 min | — | Live demo (below) |

Each page has a **Speaker notes** expander with the key points.

## Live demo script

The register holds **38 unseen test cows, 8 photos each**. Cow **M124 is deliberately not registered**. The photos in `~/mpala_data/demo_queries/` were never used for registration; `expected_answers.csv` lists what the system answers for each.

1. Upload `01_cow-012_right.jpg`: the system finds the muzzle, shows the crop and names **cow 012**. Point at the registered thumbnails to show they match.
2. Upload one or two more `_right` photos.
3. Upload `07_cow-M124_unknown.jpg`: the system **wrongly** names it **M77**. Say: *"This is the open-set weakness from page 8: M124 and M77 look alike in our embedding space, and the similarity (0.93) is above our threshold."*
4. Optional: in **Register a cow**, register M124 from 2–3 photos in `~/mpala_data/by_animal/M124/`, then upload the same query again; it should now be named correctly. This shows that a new cow can be added without retraining.

If the professor wants to choose: let them pick any photo from `~/mpala_data/by_animal/<cow>/` for a test cow (the 39 test cows are those in the Herd tab). Some answers will be wrong: on queries the register has not seen, the system is right about 56 % of the time. Say so before you start.

## Likely questions and answers

**Why is accuracy 90 % on one page but lower in the demo?**
Rank-1 (90 %) compares a photo against *every* other photo of every test cow. The demo compares it against a few registration photos per cow, and also has to decide whether the cow is registered at all. That is the harder, deployment-realistic task, and we report both.

**Why didn't WCE help?**
Imbalance is mild (median 17 photos, ratio 15.8), and WCE corrects the classifier's bias toward large classes, but re-identification of unseen cows doesn't use the classifier. Changes were within ±1 point, which is noise for a single seed.

**Why didn't augmentation help?**
The backbone was frozen, so augmented photos only produce noisier features; the network can't learn to ignore rotation or blur. It did help the rarest cows (+3 to +5 points), and the fine-tune with online augmentation (run G) improved the most.

**Why use CLAHE if raw crops scored better?**
The brief requires it, and we measured its effect instead of assuming it. It sharpens ridges 10.5× visually but moves images away from the natural-photo statistics ImageNet features expect. Fine-tuning deeper layers is how the network could learn to use that detail.

**Is 90 % inflated?**
Possibly somewhat: each cow was photographed within one or two sessions, so query and gallery photos share lighting and angle. There is no identity leakage (verified live), but photos taken months apart would be a harder test.

**Why horizontal flip?**
The brief lists it, but a mirrored muzzle is a different print. Our ablation applied all augmentations together, so we can't isolate it; removing it is on our next-steps list.

**Why no GPU latency?**
No GPU was available after the Colab compute ran out. We measured CPU only, and we discarded the automated Week 4 timing because other jobs were using the CPU during it.

**How would you improve it?**
Full fine-tuning on a GPU (run G was still improving), ArcFace-style losses for tighter clusters and better rejection, and photographing the same cows weeks apart.

**How do you know there is no leakage?**
Page 4: the split is checked by cow ID, by MD5 hash of the image content (catches the same photo under two names) and by filename, and every later stage re-checks the hashes against the Week 1 manifest.

## If something goes wrong

| Problem | Fix |
|---|---|
| Demo page is slow | It is loading YOLO and ResNet50 the first time; open it before you start |
| "No cows are registered" | Herd tab → **Load these cows** (test, 8 photos) |
| Port already in use | `uv run streamlit run app/presentation.py --server.port 8502` |
| A page errors | Every page except the demo works from `outputs/` alone; skip to the next page and continue |
