"""Generates Week2_Preprocessing_YOLO_Baselines.ipynb (run: uv run python scripts/build_week2.py)."""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
FINDINGS = ROOT / "scripts" / "week2_findings.md"      # written after a verified run; omitted if absent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# MPALA — Week 2: Preprocessing, YOLO ROI Detection & Model Development
**DSA4050A Deep Learning for Computer Vision — Term Project**
**Team:** Lesala (Student A) · Calvin Gacheru (Student B)

| Deliverable | Section | Owner |
|---|---|---|
| YOLO muzzle ROI detection, cropping and resizing to 300 × 300 | §3 | Calvin (B) |
| Cropped YOLO ROI output samples | §3.5 | Calvin (B) |
| Modular PyTorch preprocessing module (CLAHE + unsharp mask) | §4 | Lesala (A) |
| Transfer learning on VGG16_BN and ResNet50 with custom FC heads, SGD/Adam with LR decay | §5 | Calvin (B) |
| Preprocessing ablation (enhanced vs raw crops) | §5 | Lesala (A) |
| Baseline training loss/accuracy curves over 50 epochs | §5.4 | Both |

**Running locally.** `uv sync`, then run this notebook with the "Python 3.11 (mpala)" kernel. Week 1 must have run first. Week 2 reads its split from `outputs/week1/splits/` and its images from `~/mpala_data/`.

**Resumable.** Every expensive step caches its result under `~/mpala_data/week2/` and is skipped on a re-run:
- detector weights
- the 4,986 crops
- backbone features

Small results (figures, CSVs, metrics) go to `outputs/week2/`.
""")

md(r"""
### Compute plan for a CPU-only machine

This machine has a 4-core CPU and no GPU. Measured costs:

| Step | Measured cost |
|---|---|
| Full ResNet50 fine-tuning at 300 px | about 1,340 ms per image, roughly 1 hour per epoch |
| YOLOv5-n training at 640 px on the 24-megapixel originals | dominated by decoding each photo again on every step |

Running the original Colab plan (YOLO at 640 px for 40 epochs, then three backbones fine-tuned for 30 epochs each) would take several days. The plan below keeps every method from the brief and changes only how much compute each step uses.

| Step | Colab plan | Local plan | Why it is equivalent |
|---|---|---|---|
| Detector | YOLOv5-s, 640 px, all train images, 40 epochs | **YOLOv5-n** (Ultralytics `yolov5nu`), **320 px**, COCO backbone **frozen**, up to **6 images per train animal**, early stopping | One large object per image: the median muzzle box covers 21 % of the frame, so it is still about 150 px wide at 320 px. Detection does not need every photo of every cow. |
| Detector inputs | full 24 MP JPEGs decoded on every step | 640 px copies made once | YOLO labels are normalised, so they are unchanged. |
| Crops | from the full-resolution photo | from the full-resolution photo | Unchanged. The 300 × 300 crop keeps all available ridge detail. |
| Classifiers | full fine-tuning, 30 epochs | **frozen ImageNet backbone; features cached once; the same custom FC head trained for 50 epochs** | A frozen backbone in eval mode gives identical features every epoch, so caching them is exact. Fine-tuning the last block is covered in Week 3. |
""")

md("## 1. Setup & configuration")

code(r"""
import os, re, io, json, time, shutil, hashlib, random, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from IPython.display import display, Code
import torch
import torch.nn as nn

from mpala import config
from mpala.config import SEED, NUM_WORKERS

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.max_columns", 50)
config.seed_everything(SEED)
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))      # one thread per physical core
DEVICE = "cpu"

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_ROOT     = config.DATA_ROOT
WEEK1_DIR     = config.OUTPUT_ROOT / "week1"
OUTPUT_DIR    = config.week_dir(2)                      # outputs/week2 (versioned)
FIG_DIR       = OUTPUT_DIR / "figures"
WORK_DIR      = DATA_ROOT / "week2"                     # large, cached artefacts (not versioned)
BY_ANIMAL_DIR = DATA_ROOT / "by_animal"
LABELS_DIR    = DATA_ROOT / "labels_by_animal"
CROPS_DIR     = DATA_ROOT / "crops_300"
YOLO_DS_DIR   = WORK_DIR / "yolo_dataset"
YOLO_RUNS     = WORK_DIR / "yolo_runs"
FEAT_DIR      = WORK_DIR / "features"
HEAD_RUNS     = WORK_DIR / "runs"
for d in (WORK_DIR, FEAT_DIR, HEAD_RUNS, OUTPUT_DIR / "yolo"):
    d.mkdir(parents=True, exist_ok=True)

# ── YOLO ROI detection (Calvin) ────────────────────────────────────────────
YOLO_MODEL       = "yolov5nu.pt"   # YOLOv5-n, Ultralytics anchor-free release
YOLO_IMGSZ       = 320
YOLO_EPOCHS      = 20
YOLO_PATIENCE    = 5
YOLO_FREEZE      = 10              # freeze the 10 backbone layers (COCO features)
YOLO_TRAIN_PER_ANIMAL = 6          # detector training images per train animal
YOLO_VAL_PER_ANIMAL   = 4          # detector validation images per val animal
YOLO_CONF        = 0.25            # minimum confidence for a detection to be used as the ROI
CROP_SIZE        = 300             # brief: 300 × 300
CROP_PAD         = 0.10            # 10 % margin around the box before squaring
USE_GT_FALLBACK  = True            # if YOLO misses, use the hand-drawn box (logged as roi_source = "gt_fallback")
RETRAIN_YOLO = RECROP = False      # True = ignore the cached result and redo the step

# ── Preprocessing (Lesala) — inspected in §4 ───────────────────────────────
PREPROCESS = dict(clip_limit=2.0, tile_grid=8, sigma=1.5, amount=1.0, threshold=2)

# ── Baseline classifiers (Calvin) ──────────────────────────────────────────
HEAD_EPOCHS  = 50                  # brief: 30–50
HOLDOUT_FRAC = 0.20                # share of each train animal's images held out for closed-set accuracy
FEAT_BATCH   = 32
RUNS = [
    # name                     backbone            input crops      optimizer + LR decay
    dict(name="resnet50_enhanced_sgd",  arch="resnet50", enhance=True,  optimizer="sgd",  lr=0.05, scheduler="cosine"),
    dict(name="resnet50_enhanced_adam", arch="resnet50", enhance=True,  optimizer="adam", lr=1e-3, scheduler="plateau"),
    dict(name="vgg16bn_enhanced_sgd",   arch="vgg16_bn", enhance=True,  optimizer="sgd",  lr=0.05, scheduler="cosine"),
    dict(name="resnet50_raw_sgd",       arch="resnet50", enhance=False, optimizer="sgd",  lr=0.05, scheduler="cosine"),
]

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()

def md5_of(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()

print(f"Device: {DEVICE} | torch threads: {torch.get_num_threads()} | DataLoader workers: {NUM_WORKERS}")
print("DATA_ROOT:", DATA_ROOT, "| OUTPUT_DIR:", OUTPUT_DIR.relative_to(config.PROJECT_ROOT))
""")

md(r"""
## 2. Week 1 inputs (same files, MD5-verified)

Week 2 uses exactly the images and the animal-level split that Week 1 produced. Every image is checked against the MD5 hash recorded in Week 1's split manifest before it is used.
""")

code(r"""
need = [WEEK1_DIR / "splits" / "split_manifest.csv", WEEK1_DIR / "run_config.json"]
missing = [str(p) for p in need if not p.exists()]
assert not missing, f"Run the Week 1 notebook first; missing: {missing}"
split_df = pd.read_csv(WEEK1_DIR / "splits" / "split_manifest.csv", dtype={"animal_id": str})
week1_cfg = json.loads((WEEK1_DIR / "run_config.json").read_text())

with ThreadPoolExecutor(max_workers=8) as ex:
    ok = np.array(list(ex.map(lambda r: (DATA_ROOT / r[0]).exists() and md5_of(DATA_ROOT / r[0]) == r[1],
                              zip(split_df["filepath"], split_df["md5"]))))
bad = split_df[~ok]
assert bad.empty, f"{len(bad)} images missing or changed since Week 1, e.g. {bad['filepath'].head(3).tolist()}. Re-run Week 1."
print(f"PASS  all {len(split_df)} images present and MD5-identical to Week 1 "
      f"(Roboflow v{week1_cfg['roboflow_version']}, seed {week1_cfg['seed']})")
display(split_df.groupby("split").agg(animals=("animal_id", "nunique"), images=("filepath", "size"))
        .reindex(["train", "val", "test"]))
""")

md(r"""
## 3. YOLO muzzle ROI detection *(Calvin Gacheru — Student B)*

**Pipeline order: detect → crop → enhance.**
1. The detector is trained on the raw photographs, because those are what the camera produces in the field.
2. CLAHE and sharpening (§4) are applied afterwards to the 300 × 300 crop, so contrast equalisation works on the muzzle itself rather than on the sky, soil and head around it.

**The detector follows the Week 1 animal split.** YOLO trains on *train* animals, selects its best epoch on *val* animals, and reports mAP on *test* animals. The test-animal crops therefore come from a detector that has never seen those cows.

### 3.1 Shared ROI helpers (`mpala/muzzle_roi.py`, reused in Week 4 for end-to-end latency)
""")

code(r"""
import mpala.muzzle_roi as muzzle_roi
Code(filename=muzzle_roi.__file__, language="python")
""")

code(r"""
from mpala.muzzle_roi import (load_rgb, yolo_to_xyxy, crop_square, center_box, box_iou, MuzzleCropper,
                              pretrained_yolo, downscaled_copy)
from mpala.ingest import parse_yolo_label

class_names = week1_cfg.get("class_names", ["muzzle"])
MUZZLE_IDX = next((i for i, n in enumerate(class_names) if str(n).lower() == "muzzle"), 0)

def gt_muzzle_box(aid, filename):
    # Largest hand-annotated muzzle box (normalised cx, cy, w, h), or None.
    boxes = [b[1:] for b in (parse_yolo_label(LABELS_DIR / aid / f"{Path(filename).stem}.txt") or [])
             if b[0] == MUZZLE_IDX]
    return max(boxes, key=lambda b: b[2] * b[3]) if boxes else None

split_df["gt_box"] = [gt_muzzle_box(a, Path(f).name) for a, f in zip(split_df["animal_id"], split_df["filepath"])]
print("Images with a hand-drawn muzzle box:", split_df["gt_box"].notna().sum(), "/", len(split_df))
display(split_df.assign(has_box=split_df["gt_box"].notna()).groupby("split")["has_box"].agg(["sum", "size", "mean"])
        .rename(columns={"sum": "with_box", "size": "images", "mean": "share"}).round(3))
""")

md(r"""
### 3.2 Build the YOLO dataset (split by animal)

| Detector split | Images |
|---|---|
| train | up to 6 photos per train animal |
| val (epoch selection) | up to 4 per val animal |
| test (reported once) | every photo of the test animals |

Images without a hand-drawn box are kept, with an empty label, as background examples. Each image is stored once as a 640 px copy, so training never decodes a 24-megapixel photo.
""")

code(r"""
def take(df, per_animal):
    # Up to `per_animal` random images of every animal (seeded)
    return df.sample(frac=1.0, random_state=SEED).groupby("animal_id").head(per_animal).sort_index()

yolo_sets = {"train": take(split_df[split_df["split"] == "train"], YOLO_TRAIN_PER_ANIMAL),
             "val":   take(split_df[split_df["split"] == "val"], YOLO_VAL_PER_ANIMAL),
             "test":  split_df[split_df["split"] == "test"]}

def build_yolo_dataset():
    jobs = []
    for s, df in yolo_sets.items():
        (YOLO_DS_DIR / "images" / s).mkdir(parents=True, exist_ok=True)
        (YOLO_DS_DIR / "labels" / s).mkdir(parents=True, exist_ok=True)
        keep = set()
        for fp, aid, box in zip(df["filepath"], df["animal_id"], df["gt_box"]):
            name = f"{aid}__{Path(fp).stem}.jpg"
            keep.add(name)
            text = f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n" if box else ""   # empty = background
            (YOLO_DS_DIR / "labels" / s / f"{Path(name).stem}.txt").write_text(text)
            dst = YOLO_DS_DIR / "images" / s / name
            if not dst.exists():
                jobs.append((DATA_ROOT / fp, dst))
        for p in (YOLO_DS_DIR / "images" / s).iterdir():      # drop stale files from an earlier configuration
            if p.name not in keep:
                p.unlink()
                (YOLO_DS_DIR / "labels" / s / f"{p.stem}.txt").unlink(missing_ok=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda j: downscaled_copy(*j, max_side=640), jobs))
    cfg = {"path": str(YOLO_DS_DIR), "names": {0: "muzzle"},
           "train": "images/train", "val": "images/val", "test": "images/test"}
    (YOLO_DS_DIR / "data.yaml").write_text(json.dumps(cfg, indent=2))      # JSON is valid YAML
    return YOLO_DS_DIR / "data.yaml", len(jobs)

t0 = time.time()
DATA_YAML, n_new = build_yolo_dataset()
print(f"Downscaled {n_new} new images in {time.time() - t0:.0f}s")
display(pd.DataFrame({s: {"images": len(df), "animals": df["animal_id"].nunique(),
                          "with_box": int(df["gt_box"].notna().sum())} for s, df in yolo_sets.items()}).T)
""")

md(r"""
### 3.3 Train the detector

The COCO-pretrained YOLOv5-n is fine-tuned on the single `muzzle` class, with its backbone frozen. Training stops early when validation mAP stops improving. An interrupted run resumes from its last checkpoint.
""")

code(r"""
from ultralytics import YOLO

run_dir = YOLO_RUNS / "muzzle"
best_w, last_w = run_dir / "weights" / "best.pt", run_dir / "weights" / "last.pt"
done_flag = WORK_DIR / "yolo_done.json"
if RETRAIN_YOLO:
    shutil.rmtree(run_dir, ignore_errors=True); done_flag.unlink(missing_ok=True)

if done_flag.exists():
    print("Using the trained detector:", best_w)
else:
    t0 = time.time()
    if last_w.exists():
        print("Resuming interrupted detector training from", last_w)
        YOLO(str(last_w)).train(resume=True)
    else:
        YOLO(str(pretrained_yolo(YOLO_MODEL))).train(
            data=str(DATA_YAML), epochs=YOLO_EPOCHS, imgsz=YOLO_IMGSZ, batch=16, patience=YOLO_PATIENCE,
            freeze=YOLO_FREEZE, seed=SEED, deterministic=True, workers=NUM_WORKERS, device="cpu", amp=False,
            project=str(YOLO_RUNS), name="muzzle", exist_ok=True, plots=True, verbose=False)
    done_flag.write_text(json.dumps({"minutes": round((time.time() - t0) / 60, 1)}))

print(f"Detector training time: {json.loads(done_flag.read_text())['minutes']} min")
for f in ("results.csv", "results.png", "BoxPR_curve.png", "PR_curve.png"):
    if (run_dir / f).exists():
        shutil.copy2(run_dir / f, OUTPUT_DIR / "yolo" / f)
yolo_hist = pd.read_csv(run_dir / "results.csv")
yolo_hist.columns = yolo_hist.columns.str.strip()

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for c in ("train/box_loss", "train/cls_loss", "train/dfl_loss"):
    axes[0].plot(yolo_hist["epoch"], yolo_hist[c], label=c.split("/")[1])
axes[0].set(title="Detector training losses", xlabel="epoch"); axes[0].legend()
for c in ("val/box_loss", "val/cls_loss", "val/dfl_loss"):
    axes[1].plot(yolo_hist["epoch"], yolo_hist[c], label=c.split("/")[1])
axes[1].set(title="Detector validation losses (val animals)", xlabel="epoch"); axes[1].legend()
for c in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
    axes[2].plot(yolo_hist["epoch"], yolo_hist[c], label=c.split("/")[1].replace("(B)", ""))
axes[2].set(title="Detector accuracy (val animals)", xlabel="epoch", ylim=(0, 1.02)); axes[2].legend()
savefig("00_yolo_training")
""")

code(r"""
# Detector accuracy on animals it never saw (test split, every test image)
detector = YOLO(str(best_w))
m = detector.val(data=str(DATA_YAML), split="test", imgsz=YOLO_IMGSZ, batch=16, plots=False, verbose=False,
                 device="cpu", project=str(YOLO_RUNS), name="eval_test", exist_ok=True)
yolo_metrics = {"split": "test", "images": len(yolo_sets["test"]), "precision": float(m.box.mp),
                "recall": float(m.box.mr), "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                "inference_ms_per_image": float(m.speed["inference"])}
(OUTPUT_DIR / "yolo" / "test_metrics.json").write_text(json.dumps(yolo_metrics, indent=2))
pd.Series(yolo_metrics).to_frame("YOLOv5-n on unseen test animals")
""")

md(r"""
### 3.4 Detect and crop every image to 300 × 300

For each photograph, the **highest-confidence** muzzle box is used. It is padded by 10 %, made square, and resized to 300 × 300 with Lanczos resampling. The crop is cut from the **full-resolution** photograph.

**Horizontal alignment.** Crops are square and centred on the muzzle but not rotated. Rotating to a common angle would need landmarks such as the nostrils, and the dataset does not annotate them. The ±15° rotation augmentation in Week 3 covers the remaining tilt.

Every crop records:
- where its box came from (`yolo`, `gt_fallback` or `center_fallback`)
- the detection confidence
- the IoU with the hand-drawn box
""")

code(r"""
CROPS_CSV = OUTPUT_DIR / "crops_manifest.csv"

def crops_complete():
    if RECROP or not CROPS_CSV.exists():
        return False
    cm = pd.read_csv(CROPS_CSV, dtype={"animal_id": str})
    return set(cm["filepath"]) == set(split_df["filepath"]) and all((DATA_ROOT / p).exists() for p in cm["crop_path"])

if crops_complete():
    crops_df = pd.read_csv(CROPS_CSV, dtype={"animal_id": str})
    print(f"Using {len(crops_df)} cached crops in {CROPS_DIR}")
else:
    cropper = MuzzleCropper(best_w, conf=YOLO_CONF, imgsz=YOLO_IMGSZ, size=CROP_SIZE, pad=CROP_PAD, device="cpu")
    shutil.rmtree(CROPS_DIR, ignore_errors=True)
    rows, B, t0 = [], 16, time.time()
    recs = split_df.to_dict("records")
    with ThreadPoolExecutor(max_workers=6) as pool:
        nxt = pool.map(lambda r: load_rgb(DATA_ROOT / r["filepath"]), recs[:B])
        for i in range(0, len(recs), B):
            batch, imgs = recs[i:i + B], list(nxt)
            if i + B < len(recs):                               # decode the next batch while this one is detected
                nxt = pool.map(lambda r: load_rgb(DATA_ROOT / r["filepath"]), recs[i + B:i + 2 * B])
            dets = cropper.detect(imgs)
            saves = []
            for r, img, (pbox, conf) in zip(batch, imgs, dets):
                W, H = img.size
                gt = yolo_to_xyxy(*r["gt_box"], W, H) if r["gt_box"] else None
                if pbox is not None:             box, src = pbox, "yolo"
                elif USE_GT_FALLBACK and gt:     box, src = gt, "gt_fallback"
                else:                            box, src = center_box(W, H), "center_fallback"
                out = CROPS_DIR / r["animal_id"] / Path(r["filepath"]).name
                out.parent.mkdir(parents=True, exist_ok=True)
                saves.append((img, box, out))
                rows.append({"filepath": r["filepath"], "crop_path": str(out.relative_to(DATA_ROOT)),
                             "animal_id": r["animal_id"], "split": r["split"], "roi_source": src, "conf": conf,
                             "iou_vs_gt": box_iou(pbox, gt) if (pbox is not None and gt) else np.nan,
                             "has_gt": gt is not None, "img_w": W, "img_h": H,
                             "x0": box[0], "y0": box[1], "x1": box[2], "y1": box[3]})
            list(pool.map(lambda s: crop_square(s[0], s[1], CROP_SIZE, CROP_PAD).save(s[2], quality=95), saves))
            if (i // B) % 50 == 0:
                print(f"  {i + len(batch):5d}/{len(recs)}  ({time.time() - t0:.0f}s)")
    crops_df = pd.DataFrame(rows)
    crops_df.to_csv(CROPS_CSV, index=False)
    print(f"Cropped {len(crops_df)} images in {(time.time() - t0) / 60:.1f} min")

print(crops_df["roi_source"].value_counts().to_string())
""")

code(r"""
# ROI quality per split: detection rate, confidence, and agreement with the hand-drawn boxes
summary = crops_df.groupby("split").agg(
    images=("filepath", "size"),
    yolo_detected=("roi_source", lambda s: (s == "yolo").mean()),
    mean_conf=("conf", lambda s: s[s > 0].mean()),
    median_iou=("iou_vs_gt", "median"),
    iou_over_0_5=("iou_vs_gt", lambda s: (s.dropna() > 0.5).mean())).reindex(["train", "val", "test"])
summary.to_csv(OUTPUT_DIR / "roi_quality.csv")
display(summary.style.format({"yolo_detected": "{:.1%}", "mean_conf": "{:.3f}", "median_iou": "{:.3f}",
                              "iou_over_0_5": "{:.1%}"}))
no_gt = crops_df[~crops_df["has_gt"]]
print(f"Images without a hand-drawn box: {len(no_gt)}; YOLO found a muzzle in {(no_gt['roi_source'] == 'yolo').mean():.1%}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(crops_df["iou_vs_gt"].dropna(), bins=40, color="#4C72B0", edgecolor="white")
axes[0].axvline(0.5, color="crimson", ls="--")
axes[0].set(title="IoU: YOLO box vs hand-drawn box", xlabel="IoU", ylabel="# images")
axes[1].hist(crops_df.loc[crops_df["conf"] > 0, "conf"], bins=40, color="#55A868", edgecolor="white")
axes[1].set(title="YOLO detection confidence", xlabel="confidence")
savefig("01_roi_quality")
""")

md("### 3.5 Cropped ROI output samples")

code(r"""
gt_lookup = dict(zip(split_df["filepath"], split_df["gt_box"]))

def show_detections(df, title, n=6):
    df = df.head(n)
    if df.empty:
        print("(none)", title)
        return
    fig, axes = plt.subplots(2, len(df), figsize=(3.2 * len(df), 6.6), squeeze=False)
    for j, (_, r) in enumerate(df.iterrows()):
        with Image.open(DATA_ROOT / r["filepath"]) as im:
            im.draft("RGB", (800, 800))
            img = ImageOps.exif_transpose(im).convert("RGB")
        s = img.size[0] / r["img_w"]                              # boxes are in full-resolution pixels
        axes[0, j].imshow(img)
        axes[0, j].add_patch(plt.Rectangle((r.x0 * s, r.y0 * s), (r.x1 - r.x0) * s, (r.y1 - r.y0) * s,
                                           fill=False, ec="red", lw=2))
        gt = gt_lookup[r["filepath"]]
        if gt:
            g = yolo_to_xyxy(*gt, *img.size)
            axes[0, j].add_patch(plt.Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False, ec="lime",
                                               lw=1.5, ls="--"))
        axes[0, j].set_title(f"{r.animal_id} [{r.split}]\n{r.roi_source} conf={r.conf:.2f}", fontsize=8)
        axes[1, j].imshow(Image.open(DATA_ROOT / r["crop_path"]))
        axes[1, j].set_title(f"crop {CROP_SIZE}×{CROP_SIZE}", fontsize=8)
        for a in axes[:, j]:
            a.axis("off")
    fig.suptitle(title + "   (red = ROI used, green dashed = hand-drawn)")
    savefig(re.sub(r"\W+", "_", title.lower())[:40])

test_crops = crops_df[crops_df["split"] == "test"]
show_detections(test_crops.sample(6, random_state=SEED), "YOLO ROI on unseen test animals")
show_detections(test_crops[~test_crops["has_gt"] & (test_crops["roi_source"] == "yolo")].sample(
    min(6, (~test_crops["has_gt"] & (test_crops["roi_source"] == "yolo")).sum()), random_state=SEED),
    "YOLO ROI where no box was hand-drawn")
show_detections(crops_df.dropna(subset=["iou_vs_gt"]).sort_values("iou_vs_gt"), "Worst YOLO boxes (lowest IoU)")
show_detections(crops_df[crops_df["roi_source"] != "yolo"], "Missed by YOLO (fallback used)")
""")

md(r"""
## 4. Preprocessing module: CLAHE + unsharp mask *(Lesala — Student A)*

Both filters run on the 300 × 300 crop. They are written as **torchvision-compatible transforms** (PIL image in, PIL image out), so they can be placed in any `transforms.Compose` and switched on or off for ablations.

**CLAHE** (Contrast-Limited Adaptive Histogram Equalization) is applied to the L (lightness) channel of the LAB colour space, so colour is preserved.
- `clip_limit` caps how much contrast is amplified, which stops glare and noise from being blown up.
- `tile_grid` sets the grid of local patches, e.g. 8 × 8.

**Unsharp mask:** `sharp = img + amount·(img − GaussianBlur(img, σ))`.
- The `threshold` leaves flat areas unchanged, so sensor noise is not sharpened.
- A σ of about 1–2 px matches the scale of the beads and ridges in a 300 px crop.
""")

code(r"""
import mpala.muzzle_preprocess as muzzle_preprocess
Code(filename=muzzle_preprocess.__file__, language="python")
""")

code(r"""
from mpala.muzzle_preprocess import CLAHE, UnsharpMask, MuzzleEnhance, build_transform, sharpness, rms_contrast

demo = crops_df[crops_df["roi_source"] == "yolo"].sample(4, random_state=SEED)
variants = {
    "raw crop": lambda im: im,
    "CLAHE": CLAHE(PREPROCESS["clip_limit"], PREPROCESS["tile_grid"]),
    "unsharp mask": UnsharpMask(PREPROCESS["sigma"], PREPROCESS["amount"], PREPROCESS["threshold"]),
    "CLAHE + unsharp": MuzzleEnhance(**PREPROCESS),
}
fig, axes = plt.subplots(len(demo), len(variants), figsize=(3.4 * len(variants), 3.4 * len(demo)))
for i, (_, r) in enumerate(demo.iterrows()):
    im = Image.open(DATA_ROOT / r["crop_path"]).convert("RGB")
    for j, (name, fn) in enumerate(variants.items()):
        axes[i, j].imshow(fn(im))
        axes[i, j].axis("off")
        if i == 0:
            axes[i, j].set_title(name)
fig.suptitle(f"Preprocessing pipeline — {MuzzleEnhance(**PREPROCESS)}", fontsize=10)
savefig("02_preprocessing_before_after")
""")

code(r"""
# Zoomed detail: the centre 100×100 px, where the beads and ridges are
r = demo.iloc[0]
im = Image.open(DATA_ROOT / r["crop_path"]).convert("RGB")
box = (100, 100, 200, 200)
fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
axes[0].imshow(im.crop(box), interpolation="nearest"); axes[0].set_title("raw (centre 100×100, zoomed)")
axes[1].imshow(MuzzleEnhance(**PREPROCESS)(im).crop(box), interpolation="nearest"); axes[1].set_title("CLAHE + unsharp")
for a in axes:
    a.axis("off")
savefig("03_preprocessing_zoom")
""")

code(r"""
# Parameter sweeps on one crop: CLAHE clip limit × tile grid, and unsharp amount × sigma
clips, tiles = [1.0, 2.0, 3.0, 4.0], [4, 8, 16]
fig, axes = plt.subplots(len(tiles), len(clips), figsize=(3 * len(clips), 3 * len(tiles)))
for i, t in enumerate(tiles):
    for j, c in enumerate(clips):
        out = CLAHE(c, t)(im)
        axes[i, j].imshow(out); axes[i, j].axis("off")
        axes[i, j].set_title(f"clip={c}, grid={t}×{t}\ncontrast={rms_contrast(out):.3f}", fontsize=8)
fig.suptitle("CLAHE parameter sweep")
savefig("04_clahe_sweep")

amounts, sigmas = [0.5, 1.0, 1.5, 2.0], [1.0, 1.5, 2.5]
fig, axes = plt.subplots(len(sigmas), len(amounts), figsize=(3 * len(amounts), 3 * len(sigmas)))
for i, s in enumerate(sigmas):
    for j, a in enumerate(amounts):
        out = UnsharpMask(s, a, PREPROCESS["threshold"])(im)
        axes[i, j].imshow(out.crop(box), interpolation="nearest"); axes[i, j].axis("off")
        axes[i, j].set_title(f"σ={s}, amount={a}\nsharpness={sharpness(out):.0f}", fontsize=8)
fig.suptitle("Unsharp mask sweep (centre 100×100 zoom)")
savefig("05_unsharp_sweep")
""")

code(r"""
# Quantitative effect on 200 random crops: fine detail (Laplacian variance) and RMS contrast
sample = crops_df.sample(min(200, len(crops_df)), random_state=SEED)
rows = []
for _, r in sample.iterrows():
    im = Image.open(DATA_ROOT / r["crop_path"]).convert("RGB")
    for name, fn in variants.items():
        out = fn(im)
        rows.append({"variant": name, "sharpness": sharpness(out), "rms_contrast": rms_contrast(out)})
q = pd.DataFrame(rows).groupby("variant", sort=False).agg(["median", "mean"]).round(3)
q.to_csv(OUTPUT_DIR / "preprocessing_metrics.csv")
(OUTPUT_DIR / "preprocess_config.json").write_text(json.dumps(PREPROCESS, indent=2))
print("Parameters used from here on (saved to preprocess_config.json):", PREPROCESS)
q
""")

md(r"""
## 5. Transfer-learning baselines: ResNet50 & VGG16_BN *(Calvin Gacheru — Student B; preprocessing ablation: Lesala — Student A)*

### Evaluation protocol with a strict animal split
A softmax classifier can only name animals it was trained on, and Week 1 deliberately keeps val and test animals out of training. Two questions are therefore measured separately:

| Question | Data | Metric |
|---|---|---|
| Can the model tell *known* cows apart? (closed-set classification) | **Train animals only.** 80 % of each animal's images are used to fit and 20 % are held out. | holdout accuracy and loss curves |
| Do the learned features work on *new* cows? (re-identification) | **Val animals** select the best epoch; **test animals** are reported once. Neither is ever trained on. | rank-1, rank-5, mAP and one-shot accuracy of nearest-neighbour matching |

The second question is the deployment task: register a new cow from a few photos, then recognise it later. Week 3's Triplet/FaceNet model optimises it directly, and these baselines are the numbers to beat.

### Model
- An ImageNet-pretrained **ResNet50** (2048-d) or **VGG16_BN** (512-d, global-average-pooled) backbone, **frozen**.
- The custom head: `Linear(→512) → BatchNorm → ReLU → Dropout(0.3) → Linear(n_animals)`.
- The **embedding** used for re-identification is the L2-normalised 512-d hidden layer of the head, which is the part the model learns. The plain ImageNet backbone features are evaluated as a reference.

### Training
- 50 epochs of plain cross-entropy with no augmentation. This is the clean baseline that Week 3's weighted cross-entropy and heavy augmentation are compared against.
- Optimizers and LR decay:
  - SGD with Nesterov momentum, linear warm-up, then cosine decay
  - AdamW with ReduceLROnPlateau on the holdout loss

### Comparisons
- Runs differ in **one factor at a time**:
  - backbone: ResNet50 vs VGG16_BN
  - optimizer: SGD vs Adam
  - input: enhanced vs raw crops (the preprocessing ablation)
""")

code(r"""
import mpala.muzzle_train as muzzle_train
Code(filename=muzzle_train.__file__, language="python")
""")

md("### 5.1 Datasets: closed-set fit/holdout from train animals, re-ID sets from val/test animals")

code(r"""
from mpala.muzzle_dataset import MuzzleDataset
from mpala.muzzle_train import cached_features, fit_head, head_scores, head_embed, reid_metrics, FeatureHead

crops_df["file_key"] = crops_df["animal_id"] + "/" + crops_df["crop_path"].map(lambda p: Path(p).name)

# Image-level fit/holdout split inside the TRAIN animals (saved, so Week 3 uses the identical split)
CLS_SPLIT_CSV = OUTPUT_DIR / "cls_split.csv"
if CLS_SPLIT_CSV.exists():
    cls_split = pd.read_csv(CLS_SPLIT_CSV, dtype={"animal_id": str})
else:
    rng = np.random.default_rng(SEED)
    parts = []
    for aid, g in crops_df[crops_df["split"] == "train"].groupby("animal_id"):
        idx = rng.permutation(len(g))
        n_hold = max(1, int(round(HOLDOUT_FRAC * len(g))))
        parts.append(g.iloc[idx].assign(cls_split=["holdout"] * n_hold + ["fit"] * (len(g) - n_hold)))
    cls_split = pd.concat(parts)[["file_key", "animal_id", "cls_split"]]
    cls_split.to_csv(CLS_SPLIT_CSV, index=False)
assert set(cls_split["file_key"]) == set(crops_df.loc[crops_df["split"] == "train", "file_key"])

sets = {"fit": cls_split.loc[cls_split["cls_split"] == "fit", "file_key"].tolist(),
        "holdout": cls_split.loc[cls_split["cls_split"] == "holdout", "file_key"].tolist(),
        "val": crops_df.loc[crops_df["split"] == "val", "file_key"].tolist(),
        "test": crops_df.loc[crops_df["split"] == "test", "file_key"].tolist()}
animals = {k: {f.split("/")[0] for f in v} for k, v in sets.items()}
assert animals["fit"] == animals["holdout"], "every train animal must appear in both fit and holdout"
assert not set(sets["fit"]) & set(sets["holdout"]), "LEAK: image in both fit and holdout"
for a in ("val", "test"):
    assert not animals["fit"] & animals[a], f"LEAK: train animal in {a}"
assert not animals["val"] & animals["test"], "LEAK: animal in both val and test"
LABEL_MAP = {a: i for i, a in enumerate(sorted(animals["fit"]))}
display(pd.DataFrame({k: {"images": len(v), "animals": len(animals[k])} for k, v in sets.items()}).T)
print(f"PASS  no image or animal leakage | {len(LABEL_MAP)} classes")
""")

md(r"""
### 5.2 Backbone features (computed once, cached)

Each (backbone, preprocessing) pair runs over all 4,986 crops once. The features are cached in `~/mpala_data/week2/features/` and reused by every run and by Week 3.
""")

code(r"""
FEATURE_SETS = sorted({(r["arch"], r["enhance"]) for r in RUNS})
features = {}
for arch, enhance in FEATURE_SETS:
    name = f"{arch}_{'enhanced' if enhance else 'raw'}"
    tf = build_transform(CROP_SIZE, enhance=enhance, params=PREPROCESS)
    ds_all = MuzzleDataset(CROPS_DIR, files=crops_df["file_key"].tolist(), transform=tf)
    print(f"── {name}")
    t0 = time.time()
    X, keys = cached_features(arch, ds_all, FEAT_DIR / f"{name}.npz", batch_size=FEAT_BATCH,
                              num_workers=NUM_WORKERS, device=DEVICE)
    features[name] = (X, {k: i for i, k in enumerate(keys)})
    print(f"   {X.shape} in {time.time() - t0:.0f}s")
""")

code(r"""
def split_arrays(name):
    X, index = features[name]
    def get(files, labelled=True):
        idx = [index[f] for f in files]
        ids = np.array([f.split("/")[0] for f in files])
        y = np.array([LABEL_MAP[a] for a in ids], dtype=np.int64) if labelled else ids
        return X[idx].astype(np.float32), y
    return {"fit": get(sets["fit"]), "holdout": get(sets["holdout"]),
            "val": get(sets["val"], labelled=False), "test": get(sets["test"], labelled=False)}

def l2n(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)

# Reference: re-identification with the plain ImageNet features, before any training on cows
reference = []
for name in features:
    d = split_arrays(name)
    for s in ("val", "test"):
        m = reid_metrics(l2n(d[s][0]), d[s][1])
        reference.append({"features": name, "split": s, **{k: m[k] for k in ("rank1", "rank5", "mAP", "one_shot_acc")}})
reference = pd.DataFrame(reference)
reference.to_csv(OUTPUT_DIR / "imagenet_feature_reid.csv", index=False)
reference.round(3)
""")

md("### 5.3 Train the classification heads")

code(r"""
results = []
for run in RUNS:
    feat_name = f"{run['arch']}_{'enhanced' if run['enhance'] else 'raw'}"
    cfg = {"epochs": HEAD_EPOCHS, "weight_decay": 1e-4, "batch_size": 64, "hidden": 512, "dropout": 0.3,
           "warmup": 3, "features": feat_name, "preprocess": PREPROCESS if run["enhance"] else None, **run}
    print(f"\n══════ {run['name']}: {run['arch']} | enhance={run['enhance']} | {run['optimizer']} lr={run['lr']} "
          f"| {run['scheduler']} | {HEAD_EPOCHS} epochs ══════")
    d = split_arrays(feat_name)
    t0 = time.time()
    model, hist = fit_head({"fit": d["fit"], "holdout": d["holdout"], "val": d["val"]}, cfg,
                           HEAD_RUNS / run["name"], seed=SEED)
    train_s = time.time() - t0
    hist.to_csv(OUTPUT_DIR / f"history_{run['name']}.csv", index=False)
    (HEAD_RUNS / run["name"] / "label_map.json").write_text(json.dumps(LABEL_MAP))
    _, ho_acc, ho_top5 = head_scores(model, *d["holdout"], nn.CrossEntropyLoss())
    val = reid_metrics(head_embed(model, d["val"][0]), d["val"][1])
    test = reid_metrics(head_embed(model, d["test"][0]), d["test"][1])
    best_epoch = torch.load(HEAD_RUNS / run["name"] / "best.pt", weights_only=False)["epoch"]
    results.append({"run": run["name"], "arch": run["arch"], "enhance": run["enhance"], "optimizer": run["optimizer"],
                    "best_epoch": best_epoch, "holdout_acc": ho_acc, "holdout_top5": ho_top5,
                    "val_rank1": val["rank1"], "test_rank1": test["rank1"], "test_rank5": test["rank5"],
                    "test_mAP": test["mAP"], "test_one_shot_acc": test["one_shot_acc"],
                    "head_train_seconds": round(train_s, 1)})
res = pd.DataFrame(results)
res.to_csv(OUTPUT_DIR / "baseline_results.csv", index=False)
""")

md("### 5.4 Baseline training curves & results")

code(r"""
histories = {r["name"]: pd.read_csv(OUTPUT_DIR / f"history_{r['name']}.csv") for r in RUNS}
for name, h in histories.items():
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    axes[0].plot(h["epoch"], h["train_loss"], label="train (fit)")
    axes[0].plot(h["epoch"], h["holdout_loss"], label="holdout")
    axes[0].set(title="Cross-entropy loss", xlabel="epoch"); axes[0].legend()
    axes[1].plot(h["epoch"], h["train_acc"], label="train (fit)")
    axes[1].plot(h["epoch"], h["holdout_acc"], label="holdout")
    axes[1].plot(h["epoch"], h["holdout_top5"], ls=":", label="holdout top-5")
    axes[1].set(title="Closed-set accuracy (train animals)", xlabel="epoch", ylim=(0, 1.02)); axes[1].legend()
    axes[2].plot(h["epoch"], h["val_rank1"], label="rank-1", color="#C44E52")
    axes[2].plot(h["epoch"], h["val_mAP"], label="mAP", color="#8172B2")
    axes[2].set(title="Re-ID on UNSEEN val animals", xlabel="epoch", ylim=(0, 1.02)); axes[2].legend()
    axes[3].plot(h["epoch"], h["lr"], color="gray")
    axes[3].set(title="Learning rate", xlabel="epoch", yscale="log")
    fig.suptitle(name)
    savefig(f"06_curves_{name}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for name, h in histories.items():
    axes[0].plot(h["epoch"], h["holdout_acc"], label=name)
    axes[1].plot(h["epoch"], h["val_rank1"], label=name)
axes[0].set(title="Holdout accuracy (train animals)", xlabel="epoch", ylim=(0, 1.02))
axes[1].set(title="Val-animal re-ID rank-1", xlabel="epoch", ylim=(0, 1.02))
for a in axes:
    a.legend(fontsize=8)
savefig("07_curves_comparison")

ref_test = reference[reference["split"] == "test"].set_index("features")
table = res.set_index("run")[["arch", "enhance", "optimizer", "best_epoch", "holdout_acc", "holdout_top5",
                              "test_rank1", "test_rank5", "test_mAP", "test_one_shot_acc"]].copy()
table["ImageNet-only test rank-1"] = [ref_test.loc[f"{a}_{'enhanced' if e else 'raw'}", "rank1"]
                                     for a, e in zip(table["arch"], table["enhance"])]
table.style.format({c: "{:.1%}" for c in table.columns if c not in ("arch", "enhance", "optimizer", "best_epoch")})
""")

code(r"""
# Effect of one factor at a time (percentage points)
r = res.set_index("run")
effects = pd.DataFrame({
    "ResNet50 vs VGG16_BN (enhanced, SGD)": r.loc["resnet50_enhanced_sgd"] [["holdout_acc", "test_rank1", "test_mAP"]]
                                          - r.loc["vgg16bn_enhanced_sgd"]  [["holdout_acc", "test_rank1", "test_mAP"]],
    "SGD vs Adam (ResNet50, enhanced)":     r.loc["resnet50_enhanced_sgd"] [["holdout_acc", "test_rank1", "test_mAP"]]
                                          - r.loc["resnet50_enhanced_adam"][["holdout_acc", "test_rank1", "test_mAP"]],
    "Enhanced vs raw crops (ResNet50, SGD)": r.loc["resnet50_enhanced_sgd"][["holdout_acc", "test_rank1", "test_mAP"]]
                                          - r.loc["resnet50_raw_sgd"]      [["holdout_acc", "test_rank1", "test_mAP"]],
}).T.astype(float) * 100
effects.to_csv(OUTPUT_DIR / "baseline_effects_pp.csv")
effects.round(1).astype(str) + " pp"
""")

code(r"""
# Embedding sanity check: nearest neighbours of test-animal queries (run with the best val rank-1)
best_run = res.sort_values("val_rank1", ascending=False).iloc[0]["run"]
run = next(r for r in RUNS if r["name"] == best_run)
d = split_arrays(f"{run['arch']}_{'enhanced' if run['enhance'] else 'raw'}")
ck = torch.load(HEAD_RUNS / best_run / "best.pt", weights_only=False)
model = FeatureHead(ck["feat_dim"], ck["n_classes"])
model.load_state_dict(ck["model"])
emb, ids = head_embed(model, d["test"][0]), d["test"][1]
crop_of = dict(zip(crops_df["file_key"], crops_df["crop_path"]))
sim = emb @ emb.T
np.fill_diagonal(sim, -np.inf)
queries = np.random.default_rng(SEED).choice(len(ids), size=4, replace=False)
fig, axes = plt.subplots(len(queries), 6, figsize=(15, 2.7 * len(queries)), squeeze=False)
for i, q in enumerate(queries):
    for j, k in enumerate([q, *np.argsort(-sim[q])[:5]]):
        axes[i, j].imshow(Image.open(DATA_ROOT / crop_of[sets["test"][k]]))
        axes[i, j].axis("off")
        ok = "query" if j == 0 else ("✓" if ids[k] == ids[q] else "✗")
        axes[i, j].set_title(f"{ok} {ids[k]}" + ("" if j == 0 else f" ({sim[q, k]:.2f})"), fontsize=8,
                             color="black" if j == 0 else ("green" if ids[k] == ids[q] else "red"))
fig.suptitle(f"{best_run}: top-5 neighbours of unseen test animals (cosine similarity)")
savefig("08_test_neighbours")
""")

md("## 6. Outputs for Week 3")

code(r"""
selection = {"best_run": best_run, "label_map": LABEL_MAP, "preprocess": PREPROCESS, "crop_size": CROP_SIZE,
             "feature_cache": {n: str(FEAT_DIR / f"{n}.npz") for n in features},
             "yolo_weights": str(best_w), "yolo_imgsz": YOLO_IMGSZ}
(OUTPUT_DIR / "week2_selection.json").write_text(json.dumps(selection, indent=2))
print("Week 2 outputs in", OUTPUT_DIR.relative_to(config.PROJECT_ROOT))
for p in sorted(OUTPUT_DIR.rglob("*")):
    if p.is_file():
        print(f"  {str(p.relative_to(OUTPUT_DIR)):55s} {p.stat().st_size / 1024:8.1f} KB")
""")

if FINDINGS.exists():
    md(FINDINGS.read_text())

md(r"""
### Hand-off to Week 3
- **Crops:** `~/mpala_data/crops_300/<animal_id>/`, listed in `outputs/week2/crops_manifest.csv`
- **Fit/holdout split of the train animals:** `outputs/week2/cls_split.csv`
- **Cached backbone features:** `~/mpala_data/week2/features/`
- **Modules:** `mpala.muzzle_roi`, `mpala.muzzle_preprocess` and `mpala.muzzle_train`

Weighted cross-entropy plugs into `fit_head(..., criterion=nn.CrossEntropyLoss(weight=w))`. The baseline numbers above form the "before" column of the Week 3 ablation table.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "mpala", "display_name": "Python 3.11 (mpala)", "language": "python"},
                  "language_info": {"name": "python", "version": "3.11"}}
out = ROOT / "Week2_Preprocessing_YOLO_Baselines.ipynb"
nbf.write(nb, out)
print("wrote", out)
