"""Generates notebooks/Week1_Data_EDA_and_Split.ipynb (run: uv run python scripts/build_week1.py)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# MPALA — Week 1: Field Protocol, Dataset Ingestion & Strict ID Partitioning
**DSA4050A Deep Learning for Computer Vision — Term Project**
**Team:** Lesala · Calvin Gacheru

| Deliverable | Section |
|---|---|
| Field data collection protocol | §1 |
| Metadata parsing: `animal_id`, capture time, source format | §4 |
| Quality filtering and curation | §5 |
| EDA: class frequency per animal, resolution distribution | §6 |
| Data-splitter script with **zero `animal_id` overlap** | §7 |
| Custom PyTorch `Dataset` over per-animal folders, with leakage checks | §8 |

**Running locally.** The notebook runs on a CPU-only machine with no Colab or Google Drive dependencies:

```bash
uv sync                      # Python 3.11 environment from pyproject.toml / uv.lock
uv run jupyter lab           # or pick the "Python 3.11 (mpala)" kernel in VS Code
```

The Roboflow API key is read from `.env` (`ROBOFLOW_API_KEY`). Reusable code lives in the `mpala` package (`src/mpala/`), which `uv sync` installs, so Weeks 2–4 import exactly the same splitter and dataset.

| What | Where |
|---|---|
| Images and labels (about 5 GB, kept outside OneDrive) | `~/mpala_data/` (`by_animal/`, `labels_by_animal/`, `roboflow_export/`) |
| CSVs, figures, split files (versioned in git) | `outputs/week1/` |

The Roboflow download happens once. Re-running the notebook reuses the files on disk.
""")

md(r"""
## 1. Field Data Collection Protocol

**Goal:** close-up, sharp, high-resolution RGB photographs of each animal's muzzle, in which the bead and ridge pattern is clearly visible.

**Site and sessions.** The herd was photographed at Mpala Research Centre, Laikipia County, Kenya, on 7 November 2026 (morning, afternoon and evening sessions) and 9 November 2026 (morning). The session times come from the camera filenames analysed in §4.1.

**Equipment**
- Smartphone rear main camera at full resolution, with flash and HDR off and no digital zoom beyond 2×, because digital zoom softens ridge detail.
- A camera with a telephoto zoom lens where the animal will not tolerate a close approach. It keeps the photographer 1.5–3 m away while the muzzle still fills the frame.

**Capture setup**
- The animal is restrained in a crush or head-gate with a handler present. Animals are never chased for a photograph.
- Working distance is about 30–60 cm with a phone and 1.5–3 m with a telephoto lens. The muzzle should fill at least half of the frame.
- The camera is held square to the muzzle (frontal view). A few shots at roughly ±15° are added to reflect field variation.
- Focus is set on the muzzle, burst mode is used, and sharpness is checked on screen before moving to the next animal.
- The target is 10–20 images per animal. Animals with three or fewer usable images are dropped during curation (§5).

**Lighting and timing**
- Sessions run in natural light in the early morning and the afternoon.
- Harsh midday sun is avoided because it causes specular glare on a wet muzzle. Open shade is preferred to direct sun.

**Identity and annotation**
- `animal_id` is the animal's existing ear-tag or herd number, used as ground truth. The herd uses plain numeric tags (e.g. `006`), `L`-series tags (e.g. `L32`) and `M`-series tags (e.g. `M64`).
- Images are uploaded to Roboflow, tagged with the `animal_id`, and annotated with a single `muzzle` bounding box.

**Known field constraints**
- Animals move their heads, which causes motion blur and off-angle shots.
- Wet, muddy or feed-covered muzzles hide part of the pattern.
- Glare appears on wet skin in direct sun.
- The handler's hand or the crush partly blocks the muzzle in some shots.

§4.1 checks the collected images against this protocol: capture dates and times, upload formats, resolution and muzzle size in the frame.
""")

md("## 2. Setup & configuration")

code(r"""
import io, re, json, hashlib, random, warnings
from pathlib import Path
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from IPython.display import display, Code

from mpala import config, ingest
from mpala.config import SEED, IMG_EXTS

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.max_columns", 50)
config.seed_everything(SEED)

# ── Where things live ──────────────────────────────────────────────────────
DATA_ROOT     = config.DATA_ROOT                     # ~/mpala_data (outside OneDrive)
OUTPUT_DIR    = config.week_dir(1)                   # outputs/week1 (versioned)
FIG_DIR       = OUTPUT_DIR / "figures"
EXPORT_DIR    = DATA_ROOT / "roboflow_export"
BY_ANIMAL_DIR = DATA_ROOT / "by_animal"              # <animal_id>/<image>
LABELS_DIR    = DATA_ROOT / "labels_by_animal"       # <animal_id>/<stem>.txt (YOLO)
DATA_ROOT.mkdir(parents=True, exist_ok=True)

# ── Split settings ─────────────────────────────────────────────────────────
# The brief asks for 70 % train / 30 % held out; the preprocessing guide splits the 30 % into
# validation and test so that model selection never touches the test animals.
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15
MIN_IMAGES_PER_ANIMAL = 4            # preprocessing guide: drop animals with <= 3 images

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()

print("Project root:", config.PROJECT_ROOT)
print("DATA_ROOT:   ", DATA_ROOT)
print("OUTPUT_DIR:  ", OUTPUT_DIR)
print("Roboflow:    ", f"{config.ROBOFLOW_WORKSPACE}/{config.ROBOFLOW_PROJECT} v{config.ROBOFLOW_VERSION}")
""")

md(r"""
## 3. Dataset ingestion → one folder per animal

Roboflow exports the data already split into `train/valid/test`, but the split is **random by image**, so photos of the same cow end up in several splits and leak between them.
This section **ignores Roboflow's split**. It pools every exported image, works out each image's `animal_id`, and rebuilds the data as `by_animal/<animal_id>/`.

**How `animal_id` is assigned**
1. From the image's Roboflow **tag**. Every tag other than `Cow`/`Cattle` is an animal ID, e.g. `L32`.
2. If an image has no ID tag, from a filename of the form `cattle_<animal_id>_<n>.jpg`.

Camera-timestamp names (`20261107_090627.jpg`) and `IMG_1234.jpg` names carry no animal ID, so only the tag is used for them.

**Tag corrections.** One tag is a confirmed typo. All 33 photos tagged `0656` are named `cattle_066_<n>.jpg`, and no other animal uses either ID, so they belong to animal `066`. The correction is listed in `ID_CORRECTIONS` below and logged as `tag_corrected`, so the relabel is traceable. Tags without such evidence are left unchanged: `MM105` (7 photos, 7 Nov evening) and `M105` (8 photos, 9 Nov morning) stay separate animals because nothing in the data shows they are the same cow.

**Two details matter for correctness**
- **HEIC uploads.** Roboflow re-encodes iPhone HEIC uploads as JPEG. The file keeps its real `.jpg` extension here, so these photos are not lost.
- **No duplicate copies on disk.** Files are hard-linked from the export instead of copied, so the export and the per-animal tree share the same bytes.
""")

code(r"""
project, rf_version, CLASS_NAMES = ingest.download_export(EXPORT_DIR)
print(f"Roboflow version {config.ROBOFLOW_VERSION}: preprocessing={rf_version.preprocessing}, "
      f"augmentation={rf_version.augmentation or 'none'}")
print("Classes in export:", CLASS_NAMES)

tags_df = ingest.fetch_tags(project, cache_path=OUTPUT_DIR / "roboflow_tags.csv")
print(f"Tags fetched for {len(tags_df)} project images "
      f"(the project also holds images that are not part of version {config.ROBOFLOW_VERSION})")
""")

code(r"""
ID_CORRECTIONS = {"0656": "066"}   # Roboflow tag typo, confirmed by the cattle_066_<n> filenames
ingest_df = ingest.build_by_animal(EXPORT_DIR, tags_df, BY_ANIMAL_DIR, LABELS_DIR, id_corrections=ID_CORRECTIONS)
ingest_df.to_csv(OUTPUT_DIR / "ingest_log.csv", index=False)

print("Ingest status:\n" + ingest_df["status"].value_counts().to_string())
print("\nanimal_id source:\n" + ingest_df["id_source"].value_counts().to_string())
print("\nOriginal upload format:\n" + ingest_df["original_ext"].value_counts().to_string())
problems = ingest_df[~ingest_df["status"].isin(["ok", "tag_corrected", "duplicate_augmented_copy"])]
if len(problems):
    print(f"\n{len(problems)} images need attention (see ingest_log.csv):")
    display(problems.head(20))
else:
    print("\nPASS  every image has exactly one animal ID, consistent with its filename where the filename carries one")

n_files = sum(1 for p in BY_ANIMAL_DIR.rglob("*") if p.suffix.lower() in IMG_EXTS)
n_ingested = ingest_df["animal_id"].notna().sum()
assert n_files == n_ingested, f"{n_ingested - n_files} ingested images are missing on disk"
print(f"\nPASS  every ingested image is on disk: {n_files} images in "
      f"{sum(1 for p in BY_ANIMAL_DIR.iterdir() if p.is_dir())} animal folders")
""")

md(r"""
## 4. Image manifest and metadata parsing

The manifest has one row per image, and every later step works from it.

| Group | Fields |
|---|---|
| Identity | `animal_id` |
| File | path, size, MD5 hash (finds exact duplicates) |
| Resolution | width and height after EXIF orientation |
| Capture | timestamp (EXIF if present, otherwise the camera filename), original upload format |
| Annotation | number of boxes, muzzle box size and position |
| Quality | sharpness = Laplacian variance measured *inside the muzzle box*, brightness, fraction of over-exposed pixels |

Images are decoded at reduced size (JPEG draft mode, longest side about 768 px) for the quality measures, so the 24-megapixel photos are processed quickly on a CPU.
""")

code(r"""
EXIF_IFD, DT_ORIGINAL, DT, MAKE, MODEL, ORIENT = 0x8769, 36867, 306, 271, 272, 274
MUZZLE_IDX = next((i for i, n in enumerate(CLASS_NAMES) if str(n).lower() == "muzzle"), 0)
log_ok = {(r.animal_id, r.filename): r for r in ingest_df.dropna(subset=["animal_id"]).itertuples()}

def laplacian_var(gray: np.ndarray) -> float:
    # Variance of the 4-neighbour Laplacian (higher = sharper).
    g = gray.astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())

def image_record(path: Path) -> dict:
    aid = path.parent.name
    info = log_ok[(aid, path.name)]
    rec = {"filepath": str(path.relative_to(DATA_ROOT)), "filename": path.name, "animal_id": aid,
           "ext": path.suffix.lower(), "original_ext": info.original_ext, "rf_split": info.rf_split,
           "filename_timestamp": info.filename_timestamp, "file_kb": round(path.stat().st_size / 1024, 1)}
    data = path.read_bytes()
    rec["md5"] = hashlib.md5(data).hexdigest()

    boxes = ingest.parse_yolo_label(LABELS_DIR / aid / f"{path.stem}.txt")
    rec["has_label_file"] = boxes is not None
    muzzle = [b for b in (boxes or []) if b[0] == MUZZLE_IDX]
    rec["n_boxes"], rec["n_muzzle_boxes"] = len(boxes or []), len(muzzle)
    rec["other_class_boxes"] = ",".join(str(b[0]) for b in (boxes or []) if b[0] != MUZZLE_IDX) or None
    box = max(muzzle, key=lambda b: b[3] * b[4]) if muzzle else None
    if box:
        rec.update(box_cx=box[1], box_cy=box[2], box_w=box[3], box_h=box[4], box_area_frac=box[3] * box[4])
    try:
        with Image.open(io.BytesIO(data)) as im:
            exif = im.getexif()
            sub = exif.get_ifd(EXIF_IFD) if exif else {}
            orient = exif.get(ORIENT, 1)
            rec.update(camera_make=exif.get(MAKE) or None, camera_model=exif.get(MODEL) or None,
                       exif_datetime=sub.get(DT_ORIGINAL) or exif.get(DT) or None)
            w, h = im.size
            if orient in (5, 6, 7, 8):
                w, h = h, w
            rec.update(width=w, height=h)
            im.draft("L", (768, 768))
            g = ImageOps.exif_transpose(im).convert("L")
            g.thumbnail((768, 768))
            gray = np.asarray(g)
        crop = gray
        if box:
            H, W = gray.shape
            x0, x1 = int((box[1] - box[3] / 2) * W), int((box[1] + box[3] / 2) * W)
            y0, y1 = int((box[2] - box[4] / 2) * H), int((box[2] + box[4] / 2) * H)
            c = gray[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
            if c.shape[0] > 8 and c.shape[1] > 8:
                crop = c
        rec.update(sharpness=laplacian_var(crop), brightness=float(crop.mean()),
                   overexposed_frac=float((crop >= 250).mean()), readable=True)
    except Exception as e:
        rec.update(readable=False, error=str(e)[:200])
    return rec

paths = sorted(p for p in BY_ANIMAL_DIR.rglob("*") if p.suffix.lower() in IMG_EXTS)
with ThreadPoolExecutor(max_workers=8) as ex:
    manifest = pd.DataFrame(list(ex.map(image_record, paths)))

exif_dt = pd.to_datetime(manifest["exif_datetime"], format="%Y:%m:%d %H:%M:%S", errors="coerce")
manifest["capture_dt"] = exif_dt.fillna(pd.to_datetime(manifest["filename_timestamp"], errors="coerce"))
hour = manifest["capture_dt"].dt.hour
manifest["capture_session"] = np.select([hour < 12, hour < 18], ["morning", "afternoon"], "evening")
manifest.loc[manifest["capture_dt"].isna(), "capture_session"] = "unknown"
manifest["megapixels"] = manifest["width"] * manifest["height"] / 1e6
manifest["orientation"] = np.where(manifest["width"] >= manifest["height"], "landscape", "portrait")
manifest["id_series"] = manifest["animal_id"].str.extract(r"^([A-Za-z]*)")[0].replace("", "numeric")
print(f"{len(manifest)} images, {manifest['animal_id'].nunique()} animals, {(~manifest['readable']).sum()} unreadable")
manifest.head()
""")

md(r"""
### 4.1 Per-animal metadata and field-protocol audit

The image files carry the following metadata:
- `animal_id` and its ID series (numeric, `L`, or `M`)
- original upload format (JPEG or HEIC)
- capture resolution
- capture time, wherever the camera wrote it into the filename

Roboflow removes EXIF data from exported images, so the filename is the only source of capture time. Breed, sex and age were not recorded in Roboflow, so they are not part of this dataset. If a field register is supplied as `outputs/week1/field_metadata.csv` (columns `animal_id, breed, sex, age_years`), the cell below merges it in automatically.
""")

code(r"""
animal_meta = manifest.groupby("animal_id").agg(
    id_series=("id_series", "first"),
    n_images=("filename", "size"),
    capture_dates=("capture_dt", lambda s: ",".join(sorted({d.strftime("%Y-%m-%d") for d in s.dropna()})) or None),
    upload_formats=("original_ext", lambda s: ",".join(sorted(set(s)))),
    median_megapixels=("megapixels", lambda s: round(float(s.median()), 1)),
).reset_index()

FIELD_META = OUTPUT_DIR / "field_metadata.csv"
if FIELD_META.exists():
    register = pd.read_csv(FIELD_META, dtype={"animal_id": str})
    animal_meta = animal_meta.merge(register, on="animal_id", how="left")
    print(f"Merged field register: {register['animal_id'].isin(animal_meta['animal_id']).sum()} animals matched")
animal_meta.to_csv(OUTPUT_DIR / "animal_metadata.csv", index=False)

print("Animals per ID series:", animal_meta["id_series"].value_counts().to_dict())
print("Images per upload format:", manifest["original_ext"].value_counts().to_dict())
dated = manifest.dropna(subset=["capture_dt"])
print(f"Capture time known for {len(dated)} / {len(manifest)} images ({len(dated)/len(manifest):.0%}), "
      f"covering {dated['animal_id'].nunique()} animals")
if len(dated):
    sessions = (dated.assign(date=dated["capture_dt"].dt.date)
                .groupby(["date", "capture_session"])
                .agg(images=("filename", "size"), animals=("animal_id", "nunique"),
                     first=("capture_dt", lambda s: s.min().strftime("%H:%M")),
                     last=("capture_dt", lambda s: s.max().strftime("%H:%M"))))
    sessions.to_csv(OUTPUT_DIR / "capture_sessions.csv")
    display(sessions)
animal_meta.head()
""")

md(r"""
## 5. Quality filtering & curation *(preprocessing guide, step 1)*

Images are **flagged automatically** but **removed only after a person has looked at them**. To remove an image, add its filename to `outputs/week1/manual_exclusions.csv` (column `filename`, optional `reason`) and re-run from this section.

These are always removed:
- unreadable files
- exact duplicate photos within one animal (all copies but one are removed)
- exact duplicate photos filed under **different** animals (every copy is removed, because at least one label must be wrong)
- animals left with three or fewer images after the removals above
""")

code(r"""
# Automatic flags. The sharpness threshold is relative, because sharpness depends on the camera and distance.
sharp_thr = manifest["sharpness"].quantile(0.05)
manifest["flag_blurry"]           = manifest["sharpness"] < sharp_thr
manifest["flag_dark"]             = manifest["brightness"] < 40
manifest["flag_overexposed"]      = manifest["overexposed_frac"] > 0.20
manifest["flag_no_muzzle_box"]    = manifest["has_label_file"] & (manifest["n_muzzle_boxes"] == 0)
manifest["flag_multi_muzzle_box"] = manifest["n_muzzle_boxes"] > 1
manifest["flag_stray_class"]      = manifest["other_class_boxes"].notna()
flag_cols = [c for c in manifest if c.startswith("flag_")]
print("Automatic flags (for review, not removed):")
print(manifest[flag_cols].sum().to_string())

# Exact duplicates
dup = manifest.groupby("md5")["animal_id"].agg(["nunique", "size"])
cross_md5 = set(dup.index[dup["nunique"] > 1])
manifest["dup_cross_animal"] = manifest["md5"].isin(cross_md5)
manifest["dup_within_animal"] = manifest.duplicated(["md5", "animal_id"], keep="first") & ~manifest["dup_cross_animal"]

# Manual exclusions
EXCL_PATH = OUTPUT_DIR / "manual_exclusions.csv"
if not EXCL_PATH.exists():
    pd.DataFrame(columns=["filename", "reason"]).to_csv(EXCL_PATH, index=False)
manual = set(pd.read_csv(EXCL_PATH)["filename"].dropna().astype(str))
manifest["manual_exclude"] = manifest["filename"].isin(manual)

manifest["exclude_reason"] = np.select(
    [~manifest["readable"], manifest["dup_cross_animal"], manifest["dup_within_animal"], manifest["manual_exclude"]],
    ["unreadable", "duplicate_across_animals", "duplicate_within_animal", "manual"], default="")

# Minimum-sample filter on what remains
kept_counts = manifest[manifest["exclude_reason"] == ""].groupby("animal_id").size()
too_few = set(kept_counts.index[kept_counts < MIN_IMAGES_PER_ANIMAL]) | (set(manifest["animal_id"]) - set(kept_counts.index))
manifest.loc[(manifest["exclude_reason"] == "") & manifest["animal_id"].isin(too_few), "exclude_reason"] = \
    f"animal_has_<{MIN_IMAGES_PER_ANIMAL}_images"
manifest["keep"] = manifest["exclude_reason"] == ""

print("\nExclusions:")
print(manifest["exclude_reason"].replace("", "KEPT").value_counts().to_string())
print(f"\nKept: {manifest['keep'].sum()} images from {manifest.loc[manifest['keep'], 'animal_id'].nunique()} animals "
      f"(dropped {len(too_few)} animals with < {MIN_IMAGES_PER_ANIMAL} images: {sorted(too_few)})")
if cross_md5:
    print(f"{len(cross_md5)} identical photos appear under different animal_ids; their Roboflow tags need checking.")
manifest.to_csv(OUTPUT_DIR / "manifest_full.csv", index=False)
""")

code(r"""
def show_grid(df, title, n=12, cols=6, draw_box=True):
    df = df.head(n)
    if df.empty:
        print(f"(no images) {title}")
        return
    rows = int(np.ceil(len(df) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), df.iterrows()):
        with Image.open(DATA_ROOT / r["filepath"]) as im:
            im.draft("RGB", (400, 400))
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((400, 400))
            ax.imshow(im)
            if draw_box and pd.notna(r.get("box_cx")):
                W, H = im.size
                ax.add_patch(plt.Rectangle(((r.box_cx - r.box_w / 2) * W, (r.box_cy - r.box_h / 2) * H),
                                           r.box_w * W, r.box_h * H, fill=False, ec="lime", lw=1.5))
        ax.set_title(f"{r['animal_id']}\n{r['filename'][:22]}", fontsize=7)
    fig.suptitle(title)
    savefig(re.sub(r"\W+", "_", title.lower())[:50])

show_grid(manifest.sort_values("sharpness"), "Least sharp muzzles (review for exclusion)")
show_grid(manifest[manifest["flag_overexposed"]].sort_values("overexposed_frac", ascending=False), "Most over-exposed")
show_grid(manifest[manifest["flag_no_muzzle_box"] | manifest["flag_stray_class"]], "Missing muzzle box or stray class")
""")

md("## 6. Exploratory Data Analysis")

code(r"""
kept = manifest[manifest["keep"]].copy()
per_animal = kept.groupby("animal_id").size().sort_values(ascending=False)

summary = pd.Series({
    "animals (kept)": len(per_animal),
    "images (kept)": len(kept),
    "images / animal — min": per_animal.min(),
    "images / animal — median": per_animal.median(),
    "images / animal — mean": round(per_animal.mean(), 1),
    "images / animal — max": per_animal.max(),
    "imbalance ratio (max/min)": round(per_animal.max() / per_animal.min(), 1),
    "animals with < 10 images": int((per_animal < 10).sum()),
})
display(summary.to_frame("value"))
per_animal.rename("n_images").to_csv(OUTPUT_DIR / "class_frequencies.csv")

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw={"width_ratios": [3, 1]})
axes[0].bar(range(len(per_animal)), per_animal.values, color="#4C72B0", width=1.0)
axes[0].axhline(per_animal.median(), color="crimson", ls="--", lw=1, label=f"median = {per_animal.median():.0f}")
axes[0].set(title="Images per animal (sorted) — class frequency", xlabel="animal (rank)", ylabel="# images")
axes[0].legend()
axes[1].hist(per_animal.values, bins=min(30, max(5, len(per_animal) // 3)), color="#55A868", edgecolor="white")
axes[1].set(title="Distribution of class sizes", xlabel="# images per animal", ylabel="# animals")
savefig("01_class_frequencies")
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].scatter(kept["width"], kept["height"], s=8, alpha=0.4)
axes[0].set(title="Image resolution (W × H, after EXIF rotation)", xlabel="width (px)", ylabel="height (px)")
axes[1].hist(kept["megapixels"], bins=40, color="#8172B2", edgecolor="white")
axes[1].set(title="Megapixels", xlabel="MP", ylabel="# images")
aspect = (kept["width"] / kept["height"]).round(2)
aspect.value_counts().head(10).sort_index().plot.bar(ax=axes[2], color="#C44E52")
axes[2].set(title="Aspect ratio (W/H), top 10", xlabel="", ylabel="# images")
savefig("02_resolution_distribution")

res_table = (kept.assign(resolution=kept["width"].astype(int).astype(str) + "×" + kept["height"].astype(int).astype(str))
             .groupby("resolution").agg(n_images=("filename", "size"), n_animals=("animal_id", "nunique"))
             .sort_values("n_images", ascending=False))
res_table.to_csv(OUTPUT_DIR / "resolution_table.csv")
print("Orientation:", kept["orientation"].value_counts().to_dict(), "| file types:", kept["ext"].value_counts().to_dict())
smallest = min(kept["width"].min(), kept["height"].min())
print(f"Smallest image side: {smallest} px  →  the 300×300 crop target for Week 2 "
      + ("needs no upsampling of whole images" if smallest >= 300 else "is larger than some images"))
res_table.head(10)
""")

code(r"""
# Muzzle box geometry: how much of the frame is muzzle, and how large the ROI crop is in pixels
has_box = kept[kept["box_area_frac"].notna()]
roi_px = np.sqrt(has_box["box_w"] * has_box["width"] * has_box["box_h"] * has_box["height"])
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].hist(has_box["box_area_frac"] * 100, bins=40, color="#4C72B0", edgecolor="white")
axes[0].set(title="Muzzle box area (% of image)", xlabel="%", ylabel="# images")
axes[1].hist(roi_px, bins=40, color="#55A868", edgecolor="white")
axes[1].axvline(300, color="crimson", ls="--", label="300 px target")
axes[1].legend()
axes[1].set(title="Muzzle ROI size (√(w·h) in pixels)", xlabel="px")
axes[2].hist2d(has_box["box_cx"], has_box["box_cy"], bins=25, range=[[0, 1], [0, 1]], cmap="viridis")
axes[2].invert_yaxis()
axes[2].set(title="Muzzle box centre heatmap", xlabel="x", ylabel="y")
savefig("03_muzzle_box_stats")
print(f"{(roi_px < 300).mean():.1%} of muzzle ROIs are smaller than 300 px and will be upsampled in Week 2.")
print(f"Median muzzle box covers {has_box['box_area_frac'].median():.0%} of the frame.")
print("Muzzle boxes per image:", kept["n_muzzle_boxes"].value_counts().sort_index().to_dict())
""")

code(r"""
# Field-protocol check: capture time, upload format, and image quality
fig, axes = plt.subplots(1, 4, figsize=(19, 4))
dated = kept.dropna(subset=["capture_dt"])
dated["capture_dt"].dt.hour.value_counts().sort_index().plot.bar(ax=axes[0], color="#DD8452")
axes[0].set(title=f"Capture hour ({len(dated)} images with a timestamp)", xlabel="hour of day", ylabel="# images")
kept["original_ext"].str.upper().value_counts().plot.barh(ax=axes[1], color="#937860")
axes[1].set(title="Original upload format", xlabel="# images")
axes[2].hist(np.log10(kept["sharpness"] + 1), bins=40, color="#4C72B0", edgecolor="white")
axes[2].axvline(np.log10(sharp_thr + 1), color="crimson", ls="--", label="blur flag")
axes[2].legend()
axes[2].set(title="Muzzle sharpness (log10 Laplacian variance)")
axes[3].hist(kept["brightness"], bins=40, color="#DA8BC3", edgecolor="white")
axes[3].set(title="Muzzle mean brightness (0–255)")
savefig("04_capture_and_quality")
print("Capture sessions:", kept["capture_session"].value_counts().to_dict())
""")

code(r"""
# One example per animal, with the annotated muzzle box drawn
rng = np.random.default_rng(SEED)
sample_ids = rng.choice(per_animal.index, size=min(18, len(per_animal)), replace=False)
examples = kept[kept["animal_id"].isin(sample_ids)].groupby("animal_id").sample(1, random_state=SEED)
show_grid(examples, "Example image per animal (green = annotated muzzle ROI)", n=18)
""")

code(r"""
# Why Roboflow's own split cannot be used: how many animals does it spread across splits?
spread = kept.groupby("animal_id")["rf_split"].nunique()
print(f"Roboflow's random split puts {(spread > 1).sum()} / {len(spread)} animals ({(spread > 1).mean():.0%}) "
      "into more than one of train/valid/test, which would leak animals between training and evaluation.")
print("It is discarded and the data is re-split by animal_id in §7.")
""")

md(r"""
## 7. Data-splitter script — strict `animal_id` partitioning

`mpala/split_by_animal.py` runs from the notebook and also from the command line:
```bash
uv run python -m mpala.split_by_animal --manifest outputs/week1/manifest_full.csv \
    --out-dir outputs/week1/splits --train 0.7 --val 0.15 --test 0.15 --seed 42
```

**Algorithm**
1. Shuffle the animal IDs with a fixed seed.
2. Assign each animal, together with **all** of its images, to whichever split is furthest below its target share of *images*.

**Guarantees.** Every animal is in exactly one split, and the same seed always gives the same split. `verify_split()` raises an error if any of these checks fails:
- no `animal_id` appears in two splits
- no identical image (same MD5) appears in two splits
- no file is assigned twice
- no image is dropped
""")

code(r"""
import mpala.split_by_animal as split_by_animal
Code(filename=split_by_animal.__file__, language="python")
""")

code(r"""
SPLIT_DIR = OUTPUT_DIR / "splits"
split_df, report = split_by_animal.make_split(
    manifest, fracs=(TRAIN_FRAC, VAL_FRAC, TEST_FRAC), seed=SEED,
    min_images=MIN_IMAGES_PER_ANIMAL, out_dir=SPLIT_DIR)

print("\n".join(report))
display(split_by_animal.summarize(split_df))

# Class-size distribution per split: similar shapes mean each split is representative
fig, ax = plt.subplots(figsize=(8, 4))
for s, g in split_df.groupby("split"):
    ax.hist(g.groupby("animal_id").size(), bins=20, alpha=0.5, label=f"{s} ({g['animal_id'].nunique()} animals)")
ax.set(title="Images per animal, by split", xlabel="# images per animal", ylabel="# animals")
ax.legend()
savefig("05_split_class_sizes")
""")

code(r"""
# Reproducibility and robustness: the same seed gives an identical split, and zero overlap holds for many seeds
again, _ = split_by_animal.make_split(manifest, (TRAIN_FRAC, VAL_FRAC, TEST_FRAC), SEED, MIN_IMAGES_PER_ANIMAL)
assert again.set_index("filepath")["split"].equals(split_df.set_index("filepath")["split"]), "split not reproducible"
shares = []
for s in range(20):
    d, _ = split_by_animal.make_split(manifest, (TRAIN_FRAC, VAL_FRAC, TEST_FRAC), s, MIN_IMAGES_PER_ANIMAL)
    shares.append(d["split"].value_counts(normalize=True))
print("PASS  same seed → identical split")
print("PASS  zero overlap verified for 20 different seeds; image share per split (mean and std):")
print(pd.DataFrame(shares).agg(["mean", "std"]).round(3).to_string())

# The command-line interface gives the same result as the notebook call
import subprocess, sys, tempfile
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, "-m", "mpala.split_by_animal", "--manifest", str(OUTPUT_DIR / "manifest_full.csv"),
                    "--out-dir", tmp, "--seed", str(SEED), "--min-images", str(MIN_IMAGES_PER_ANIMAL)],
                   check=True, capture_output=True)
    cli = pd.read_csv(Path(tmp) / "split_manifest.csv", dtype={"animal_id": str})
assert cli.set_index("filepath")["split"].equals(split_df.set_index("filepath")["split"]), "CLI split differs"
print("PASS  command-line run produces the identical split")
""")

md(r"""
## 8. Custom PyTorch `Dataset` and DataLoaders

`MuzzleDataset` (`mpala/muzzle_dataset.py`) builds its index by **iterating over the per-animal folders** (`by_animal/<animal_id>/*.jpg`). It can be restricted to a set of animals or files, and `from_split()` restricts it to one split from §7.

- **Labels.** By default each animal gets an integer label, sorted within the dataset. For closed-set classification, the **train** `label_map` is passed to the val and test datasets, and images of animals the map does not contain get label `-1`.
- **Unseen animals.** Because the split is by animal, val and test animals never appear in the train label map. Evaluating on them needs embedding-based re-identification (Weeks 2–3). With `return_meta=True` the dataset also returns the `animal_id` string, which that matching needs.
- **CPU loading.** DataLoaders use one worker per spare CPU core (up to four), each seeded so runs can be reproduced.
""")

code(r"""
import mpala.muzzle_dataset as muzzle_dataset
Code(filename=muzzle_dataset.__file__, language="python")
""")

code(r"""
import torch
from mpala.muzzle_dataset import MuzzleDataset, make_dataloaders, IMAGENET_MEAN, IMAGENET_STD

SPLIT_CSV = SPLIT_DIR / "split_manifest.csv"
loaders, datasets = make_dataloaders(BY_ANIMAL_DIR, SPLIT_CSV, batch_size=16, img_size=300,
                                     num_workers=config.NUM_WORKERS, seed=SEED, return_meta=True)

# Loader-level leakage checks, independent of the splitter's own checks
ids = {s: set(d.animal_ids) for s, d in datasets.items()}
files = {s: {str(p) for p, _ in d.samples} for s, d in datasets.items()}
for a, b in combinations(sorted(ids), 2):
    assert not ids[a] & ids[b], f"LEAK: animals shared between {a} and {b}"
    assert not files[a] & files[b], f"LEAK: files shared between {a} and {b}"
    print(f"PASS  {a} ∩ {b}: 0 animals, 0 files")
for s, d in datasets.items():
    expected = (split_df["split"] == s).sum()
    assert len(d) == expected, f"{s}: dataset has {len(d)} images, split says {expected}"
    print(f"PASS  {s:5s}: {len(d):5d} images, {len(d.animal_ids):4d} animals — matches split_manifest.csv")
n_unseen = sum(t == -1 for t in datasets["test"].targets())
assert n_unseen == len(datasets["test"])
print(f"PASS  all {n_unseen} test images belong to animals outside the train label map")

xb, yb, meta_b = next(iter(loaders["train"]))
print("Batch:", tuple(xb.shape), xb.dtype, "| labels:", yb[:8].tolist(), "| workers:", config.NUM_WORKERS)
""")

code(r"""
# A de-normalised training batch
mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
fig, axes = plt.subplots(2, 8, figsize=(18, 5))
for ax, img, aid in zip(axes.ravel(), xb, meta_b["animal_id"]):
    ax.imshow((img * std + mean).clamp(0, 1).permute(1, 2, 0))
    ax.set_title(aid, fontsize=8)
    ax.axis("off")
fig.suptitle("Train DataLoader batch (300×300, ImageNet-normalised, shown de-normalised)")
savefig("06_dataloader_batch")
""")

md("## 9. Outputs for Week 2")

code(r"""
kept[["filepath", "animal_id", "width", "height", "md5"]].to_csv(OUTPUT_DIR / "manifest_kept.csv", index=False)
# Recorded so later weeks use exactly the same images and split
run_config = {"data_root": str(DATA_ROOT), "roboflow_workspace": config.ROBOFLOW_WORKSPACE,
              "roboflow_project": config.ROBOFLOW_PROJECT, "roboflow_version": config.ROBOFLOW_VERSION,
              "export_format": config.EXPORT_FORMAT, "class_names": [str(c) for c in CLASS_NAMES], "seed": SEED,
              "fractions": [TRAIN_FRAC, VAL_FRAC, TEST_FRAC], "min_images_per_animal": MIN_IMAGES_PER_ANIMAL,
              "n_images_kept": int(len(kept)), "n_animals_kept": int(kept["animal_id"].nunique())}
(OUTPUT_DIR / "run_config.json").write_text(json.dumps(run_config, indent=2))

print("Week 1 outputs in", OUTPUT_DIR.relative_to(config.PROJECT_ROOT))
for p in sorted(OUTPUT_DIR.rglob("*")):
    if p.is_file():
        print(f"  {str(p.relative_to(OUTPUT_DIR)):55s} {p.stat().st_size / 1024:8.1f} KB")
""")

md(r"""
## 10. Week 1 findings

**Ingestion**
- Roboflow version 2 holds **4,994 images of 244 animals**. Every image carries exactly one animal-ID tag.
- **313 images were uploaded as iPhone HEIC** and re-encoded to JPEG by Roboflow. Keeping their real `.jpg` extension retains all of them. The earlier Colab run silently lost these 313 photos.
- **33 photos tagged `0656`** were corrected to animal `066` on the evidence of their `cattle_066_<n>` filenames.

**Curation** — **4,986 images of 242 animals** are kept.
- Animals `L11` and `M6` are dropped, with three images each.
- One photograph uploaded under both `073` and `074` is removed from both animals.
- Automatic flags are kept for review rather than removed: 250 blurry images (bottom 5 % of sharpness), 27 dark, 24 over-exposed.

**Class balance**
- Animals have 4–63 images each (median 17, mean 20.6), an imbalance ratio of **15.8**.
- 29 animals have fewer than 10 images. This motivates the weighted cross-entropy and augmentation in Week 3.

**Resolution and muzzle size**
- Photos come from several cameras: 12.2-megapixel phone images and 24-megapixel camera images (6000 × 4000) dominate. The smallest side is 780 px.
- The median muzzle box covers **21 % of the frame**, below the protocol's target of half the frame. YOLO cropping in Week 2 is therefore essential.
- Only 2.2 % of muzzle regions are smaller than the 300 px crop size.

**Capture conditions**
- Capture time is known for 858 images (17 %, from camera filenames), and those images fall into three sessions:
  - 7 November, 09:01–09:08
  - 7 November, 17:30–18:49
  - 9 November, 07:26–08:48
- This matches the early-morning and afternoon protocol. 262 of those images were taken after 18:00, in fading light.

**Annotation gap**
- **556 images (11 %) across 152 animals have no muzzle box.** They act as background images for the Week 2 detector, and their crops rely on the detector's prediction.

**Split hygiene**
- Roboflow's random split would place **224 of 242 animals (93 %)** in more than one split.
- The animal-level split gives:

  | Split | Animals | Images |
  |---|---|---|
  | train | 169 | 3,477 |
  | val | 34 | 747 |
  | test | 39 | 762 |

- Zero animal or image overlap is verified three ways: by the splitter, by the DataLoaders, and for 20 different seeds. The command-line script reproduces the split exactly.
""")

md(r"""
### Hand-off to Week 2
- **Images:** `~/mpala_data/by_animal/<animal_id>/`
- **YOLO labels:** `~/mpala_data/labels_by_animal/<animal_id>/`
- **Split:** `outputs/week1/splits/split_manifest.csv`, which includes each image's MD5 so Week 2 can verify it uses identical files
- **Shared code:** `mpala.split_by_animal` and `mpala.muzzle_dataset`, imported directly from the package

CLAHE + sharpening and YOLO cropping plug in either as the `transform` of `MuzzleDataset` or as an offline step that writes a new per-animal tree of 300 × 300 crops.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "mpala", "display_name": "Python 3.11 (mpala)", "language": "python"},
                  "language_info": {"name": "python", "version": "3.11"}}
out = ROOT / "Week1_Data_EDA_and_Split.ipynb"
nbf.write(nb, out)
print("wrote", out)
