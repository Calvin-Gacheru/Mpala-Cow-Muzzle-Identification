"""Generates Week4_Robustness_Latency_Demo.ipynb (run: uv run python scripts/build_week4.py)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
FINDINGS = ROOT / "scripts" / "week4_findings.md"      # written after a verified run; omitted if absent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# MPALA — Week 4: JPEG Robustness, Latency, t-SNE & Live Demo
**DSA4050A Deep Learning for Computer Vision — Term Project**
**Team:** Lesala (Student A) · Calvin Gacheru (Student B)

| Deliverable | Section | Owner |
|---|---|---|
| Lossy JPEG experiments at quality 100 / 50 / 25 (Pillow, 8×8 DCT) | §4 | Lesala (A) |
| CPU vs GPU latency: model load time and ms/image, model alone and end to end | §5 | Calvin (B) |
| t-SNE of the 128-d FaceNet embeddings, with cluster-separation scores | §6 | Calvin (B) |
| Live demo: register a new cow from a few photos, then identify a query photo | §7 | Both |
| Final results summary for the report | §8 | Both |

**Running locally.** `uv sync`, then run this notebook with the "Python 3.11 (mpala)" kernel. Weeks 1–3 must have run first. Week 4 reads:
- the split and MD5 hashes from `outputs/week1/`
- the crops, the fit/holdout split, the detector and the preprocessing settings from `outputs/week2/`
- the two models named in `outputs/week3/selected_models.json`

**Resumable.** Every embedding pass is cached under `~/mpala_data/week4/` and skipped on a re-run. Tables and figures go to `outputs/week4/`.

**Which model is used where** (as planned in Week 3):
- `embedding_128d`, the FaceNet/triplet model, is used for the JPEG tests, t-SNE and the demo.
- `best_overall`, the model with the highest val-animal rank-1, is used for latency. If it is a softmax classifier, it also gives the closed-set holdout accuracy at each JPEG quality.
""")

md("## 1. Setup & configuration")

code(r"""
import os, io, json, time, hashlib, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from IPython.display import display, Code
import torch
from torch.utils.data import DataLoader

from mpala import config
from mpala.config import SEED, NUM_WORKERS
from mpala.muzzle_roi import load_rgb, crop_square, box_iou, MuzzleCropper
from mpala.muzzle_preprocess import build_transform
from mpala.muzzle_train import reid_metrics
from mpala.muzzle_infer import (load_model, jpeg_roundtrip, JpegCrops, run_models, cross_reid, templates,
                                enrolment_scores, eer_threshold, open_set_rates, time_ms, MuzzleIdentifier, resolve)

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.max_columns", 50)
config.seed_everything(SEED)
CPU_THREADS = max(1, (os.cpu_count() or 2) // 2)       # one thread per physical core
torch.set_num_threads(CPU_THREADS)
DEVICE = "cpu"                                          # all accuracy experiments; §5 adds CUDA when present
HAS_CUDA = torch.cuda.is_available()

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_ROOT  = config.DATA_ROOT
WEEK1_DIR  = config.OUTPUT_ROOT / "week1"
WEEK2_DIR  = config.OUTPUT_ROOT / "week2"
WEEK3_DIR  = config.OUTPUT_ROOT / "week3"
OUTPUT_DIR = config.week_dir(4)
FIG_DIR    = OUTPUT_DIR / "figures"
WORK_DIR   = DATA_ROOT / "week4"
EMB_DIR    = WORK_DIR / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)

# ── JPEG robustness (Lesala) ───────────────────────────────────────────────
JPEG_QUALITIES  = [100, 50, 25]                  # brief
EXTRA_QUALITIES = [10]                           # stress test beyond the brief
CROP_TIERS = [None] + JPEG_QUALITIES + EXTRA_QUALITIES   # None = the stored Week 2 crop, not re-encoded
RAW_TIERS  = JPEG_QUALITIES                      # the full photo is re-encoded before detection and cropping
EVAL_BATCH = 16

# ── Latency (Calvin) ───────────────────────────────────────────────────────
LAT_WARMUP, LAT_ITERS = 10, 50                   # untimed warm-up calls, timed calls (batch 1)
LAT_BATCH   = 16                                 # batched throughput
LOAD_REPEATS = 3
THREAD_SWEEP = [1, 2, 4]
E2E_IMAGES  = 30                                 # raw test photos timed end to end (first 3 are warm-up)

# ── t-SNE and demo ─────────────────────────────────────────────────────────
TSNE_PERPLEXITY = 30
N_ENROLL = 3                                     # photos used to register a cow
QUERY_IMAGE = None                               # live demo: path to any muzzle photo to identify
NEW_COW_DIR, NEW_COW_ID = None, "new_cow"        # live demo: folder of photos of a cow to register

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()

def md5_of(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()

def tier_name(q):
    return "original" if q is None else f"Q{q}"

print(f"CPU threads: {CPU_THREADS} | CUDA available: {HAS_CUDA}"
      + (f" ({torch.cuda.get_device_name(0)})" if HAS_CUDA else "") + f" | DataLoader workers: {NUM_WORKERS}")
print("DATA_ROOT:", DATA_ROOT, "| OUTPUT_DIR:", OUTPUT_DIR.relative_to(config.PROJECT_ROOT))
""")

md(r"""
## 2. Inputs from Weeks 1–3 (MD5-verified)

Week 4 re-checks every image against the MD5 hash recorded in Week 1, then asserts that the val and test animals share no animal with the training classes.
""")

code(r"""
need = [WEEK1_DIR / "splits" / "split_manifest.csv", WEEK2_DIR / "crops_manifest.csv", WEEK2_DIR / "cls_split.csv",
        WEEK2_DIR / "week2_selection.json", WEEK3_DIR / "selected_models.json"]
missing = [str(p.relative_to(config.PROJECT_ROOT)) for p in need if not p.exists()]
assert not missing, f"Run Weeks 1-3 first; missing: {missing}"

split_df = pd.read_csv(WEEK1_DIR / "splits" / "split_manifest.csv", dtype={"animal_id": str})
with ThreadPoolExecutor(max_workers=8) as ex:
    ok = np.array(list(ex.map(lambda r: (DATA_ROOT / r[0]).exists() and md5_of(DATA_ROOT / r[0]) == r[1],
                              zip(split_df["filepath"], split_df["md5"]))))
assert ok.all(), f"{(~ok).sum()} images missing or changed since Week 1. Re-run Week 1."
print(f"PASS  all {len(split_df)} images MD5-identical to Week 1")

week2 = json.loads((WEEK2_DIR / "week2_selection.json").read_text())
sel = json.loads((WEEK3_DIR / "selected_models.json").read_text())
PREPROCESS = sel.get("preprocess") or week2["preprocess"]
CROP_SIZE = sel.get("crop_size") or week2["crop_size"]
LABEL_MAP = sel.get("label_map") or week2["label_map"]

crops_df = pd.read_csv(WEEK2_DIR / "crops_manifest.csv", dtype={"animal_id": str})
crops_df["file_key"] = crops_df["animal_id"] + "/" + crops_df["crop_path"].map(lambda p: Path(p).name)
cls_split = pd.read_csv(WEEK2_DIR / "cls_split.csv", dtype={"animal_id": str})
holdout_keys = set(cls_split.loc[cls_split["cls_split"] == "holdout", "file_key"])

test_df = crops_df[crops_df["split"] == "test"].sort_values("file_key").reset_index(drop=True)
val_df = crops_df[crops_df["split"] == "val"].sort_values("file_key").reset_index(drop=True)
holdout_df = crops_df[crops_df["file_key"].isin(holdout_keys)].sort_values("file_key").reset_index(drop=True)
test_ids, val_ids = test_df["animal_id"].to_numpy(), val_df["animal_id"].to_numpy()
holdout_y = holdout_df["animal_id"].map(LABEL_MAP).to_numpy()

assert not holdout_df["animal_id"].map(LABEL_MAP).isna().any(), "holdout animal missing from the label map"
for name, df in (("val", val_df), ("test", test_df)):
    assert not set(df["animal_id"]) & set(LABEL_MAP), f"LEAK: a {name} animal is a training class"
assert not set(val_ids) & set(test_ids), "LEAK: animal in both val and test"
print("PASS  val and test animals are disjoint from each other and from the", len(LABEL_MAP), "training classes")
display(pd.DataFrame({"test (re-ID)": [len(test_df), len(set(test_ids))], "val (threshold, t-SNE)": [len(val_df), len(set(val_ids))],
                      "holdout (closed-set)": [len(holdout_df), holdout_df["animal_id"].nunique()]},
                     index=["images", "animals"]))
""")

md(r"""
## 3. Load the selected models

The module below defines the checkpoint format that Week 3 writes and Week 4 reads:
- **`kind = "head"`**: a head trained on cached features of the frozen ImageNet backbone. At inference it is rebuilt as backbone + head.
- **`kind = "full"`**: a fine-tuned network.

Two head models with the same frozen backbone share one copy of it, so it runs once per batch.
""")

code(r"""
import mpala.muzzle_infer as muzzle_infer
Code(filename=muzzle_infer.__file__, language="python")
""")

code(r"""
def make_spec(role):
    e = sel.get(role)
    if not e:
        return None
    s = {"kind": "head", "arch": sel.get("arch", "resnet50"), "img_size": CROP_SIZE, "enhance": True, **e}
    s["checkpoint"] = str(resolve(s["checkpoint"], DATA_ROOT))
    assert Path(s["checkpoint"]).exists(), f"{role}: checkpoint not found: {s['checkpoint']}"
    return s

SPECS = {r: make_spec(r) for r in ("best_overall", "embedding_128d")}
assert SPECS["best_overall"], "selected_models.json has no best_overall entry"
EMB_ROLE = "embedding_128d" if SPECS["embedding_128d"] else "best_overall"
if EMB_ROLE == "best_overall":
    print("Week 3 selected no triplet model; the best overall model's embedding is used for §4, §6 and §7.")
ROLE = {r: s["run"] for r, s in SPECS.items() if s}
RUN_SPEC = {s["run"]: s for s in SPECS.values() if s}

MODELS, LOAD_S, shared_backbones = {}, {}, {}
for run, s in RUN_SPEC.items():
    bb = shared_backbones.get(s["arch"]) if s["kind"] == "head" else None
    MODELS[run], LOAD_S[run] = load_model(s, DEVICE, backbone=bb)
    if s["kind"] == "head":
        shared_backbones.setdefault(s["arch"], MODELS[run].backbone)

def transform_for(run):
    s = RUN_SPEC[run]
    return build_transform(s["img_size"], enhance=s["enhance"], params=PREPROCESS)

EMB_RUN, BEST_RUN = ROLE[EMB_ROLE], ROLE["best_overall"]
def embed_dim(run):
    x = transform_for(run)(Image.open(DATA_ROOT / test_df["crop_path"][0]).convert("RGB"))[None]
    with torch.inference_mode():
        return int(MODELS[run].embed(x.contiguous(memory_format=torch.channels_last)).shape[1])

models_table = pd.DataFrame([{
    "roles": ", ".join(r for r, n in ROLE.items() if n == run), "run": run, "kind": s["kind"], "arch": s["arch"],
    "img_size": s["img_size"], "enhance": s["enhance"],
    "output": "softmax classifier" if MODELS[run].is_classifier else "metric embedding",
    "embedding_dim": embed_dim(run),
    "load_s (first in process)": round(LOAD_S[run], 2)} for run, s in RUN_SPEC.items()]).set_index("run")
models_table
""")

code(r"""
# Consistency check: a frozen backbone here must reproduce the Week 2 cached features of the same crops
for run, s in RUN_SPEC.items():
    cache = week2.get("feature_cache", {}).get(f"{s['arch']}_{'enhanced' if s['enhance'] else 'raw'}")
    if s["kind"] != "head" or s["img_size"] != CROP_SIZE or not cache or not Path(cache).exists():
        continue
    z = np.load(cache)
    index = {k: i for i, k in enumerate(z["keys"])}
    keys = test_df["file_key"][:16].tolist()
    tf = transform_for(run)
    x = torch.stack([tf(Image.open(DATA_ROOT / p).convert("RGB")) for p in test_df["crop_path"][:16]])
    with torch.inference_mode():
        f = MODELS[run].backbone(x.contiguous(memory_format=torch.channels_last)).numpy()
    ref = z["feats"][[index[k] for k in keys]]
    cos = (f * ref).sum(1) / np.linalg.norm(f, axis=1) / np.linalg.norm(ref, axis=1)
    print(f"{run}: backbone features vs Week 2 cache — min cosine {cos.min():.5f}, max |diff| {np.abs(f - ref).max():.2e}")
    assert cos.min() > 0.999, "Week 4 preprocessing does not reproduce the Week 2 features"
""")

md(r"""
## 4. JPEG robustness *(Lesala — Student A)*

Field photos are often re-compressed, for example by messaging apps, cloud uploads or the phone's own storage settings. JPEG compression works on 8 × 8 pixel blocks:
1. Each block is converted to frequencies with the **DCT** (discrete cosine transform).
2. The coefficients are divided by a quantisation table and rounded. Pillow's `quality` setting scales that table.
3. Lower quality discards more of the high-frequency coefficients, and those carry the fine bead-and-ridge texture.

Two places where compression can happen are tested:

| Level | What is re-encoded | Then |
|---|---|---|
| **Crop** (worst case) | the 300 × 300 muzzle crop, at the resolution the model sees | enhance → embed |
| **Full photo** (realistic) | the whole photograph, before detection | YOLO detect → crop → enhance → embed |

Two matching protocols are reported at each quality:
- **Same quality:** gallery and queries are both compressed. This is the leave-one-out re-ID of Weeks 2–3.
- **Cross quality:** the gallery is the original image and only the query is compressed. This is a cow registered from good photos and later identified from a compressed one.

"Original" means the stored Week 2 crop (saved once at Pillow quality 95), with no further re-encoding. All tiers use the test animals, which no model has seen. Holdout accuracy (train animals, held-out images) is reported when the model is a softmax classifier.
""")

code(r"""
JPEG_RUNS = sorted({EMB_RUN, BEST_RUN})
CLS_RUNS = [n for n in JPEG_RUNS if MODELS[n].is_classifier]

def cache_file(run, scope, q, level="crop"):
    return EMB_DIR / f"{level}__{run}__{scope}__{tier_name(q)}.npz"

def crop_tier(df, scope, q, runs):
    # Embeddings (and logits) of df's crops re-encoded at quality q, for each run; cached per (run, scope, tier)
    todo = [n for n in runs if not cache_file(n, scope, q).exists()]
    groups = {}
    for n in todo:
        s = RUN_SPEC[n]
        groups.setdefault((s["img_size"], s["enhance"]), []).append(n)
    for (size, enh), names in groups.items():
        ds = JpegCrops([DATA_ROOT / p for p in df["crop_path"]], q,
                       build_transform(size, enhance=enh, params=PREPROCESS))
        loader = DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, num_workers=NUM_WORKERS)
        out, extra = run_models({n: MODELS[n] for n in names}, loader, DEVICE)
        for n in names:
            lg = out[n]["logits"]
            np.savez(cache_file(n, scope, q), keys=df["file_key"].to_numpy().astype(str), emb=out[n]["emb"],
                     logits=lg if lg is not None else np.zeros((0,)), bytes=extra["bytes"], psnr=extra["psnr"])
    res = {}
    for n in runs:
        z = np.load(cache_file(n, scope, q), allow_pickle=True)  # own cache; older files stored keys as object
        assert z["keys"].tolist() == df["file_key"].tolist(), f"stale cache {cache_file(n, scope, q).name}"
        res[n] = {k: z[k] for k in ("emb", "logits", "bytes", "psnr")}
    return res

stored_kb = np.array([os.path.getsize(DATA_ROOT / p) for p in test_df["crop_path"]]) / 1024
EMB = {}                                       # (run, scope, level, quality) -> embeddings
rows = []
for q in CROP_TIERS:
    t0 = time.time()
    print(f"── crops at {tier_name(q)}")
    te = crop_tier(test_df, "test", q, JPEG_RUNS)
    ho = crop_tier(holdout_df, "holdout", q, CLS_RUNS) if CLS_RUNS else {}
    for n in JPEG_RUNS:
        EMB[(n, "test", "crop", q)] = te[n]["emb"]
        m = reid_metrics(te[n]["emb"], test_ids)
        row = {"run": n, "level": "crop", "quality": tier_name(q),
               "mean_kB": stored_kb.mean() if q is None else te[n]["bytes"].mean() / 1024,
               "psnr_dB": np.nan if q is None else float(np.median(te[n]["psnr"])),
               **{k: m[k] for k in ("rank1", "rank5", "mAP", "one_shot_acc")}}
        if n in ho:
            p = ho[n]["logits"]
            row["holdout_acc"] = float((p.argmax(1) == holdout_y).mean())
            row["holdout_top5"] = float((np.argsort(-p, 1)[:, :5] == holdout_y[:, None]).any(1).mean())
        rows.append(row)
    print(f"   {time.time() - t0:.0f}s")

# Cross quality: compressed queries against the original gallery
for row in rows:
    q = None if row["quality"] == "original" else int(row["quality"][1:])
    c = cross_reid(EMB[(row["run"], "test", "crop", q)], EMB[(row["run"], "test", "crop", None)], test_ids)
    row["cross_rank1"], row["cross_one_shot_acc"] = c["rank1"], c["one_shot_acc"]
crop_results = pd.DataFrame(rows)
crop_results.round(4)
""")

md(r"""
### 4.1 Full-photo compression → detect → crop → embed

Each test photograph is re-encoded at full resolution, and YOLO then runs on the compressed photo. The detector's output at each quality is compared with its box on the original photo (Week 2):
- **detection rate:** the share of photos where a muzzle is still found
- **IoU:** the overlap with the original box

If YOLO misses, the Week 2 box is used so that the image is not dropped, and the miss is counted. The crop goes straight to the model without being saved, so the only lossy step is the quality being tested.
""")

code(r"""
cropper = MuzzleCropper(week2["yolo_weights"], conf=0.25, imgsz=week2["yolo_imgsz"], size=CROP_SIZE, pad=0.10, device="cpu")
tf_emb = transform_for(EMB_RUN)
photo_mb = np.array([os.path.getsize(DATA_ROOT / p) for p in test_df["filepath"]]) / 2**20

def degrade(fp, q):
    img, n = jpeg_roundtrip(load_rgb(DATA_ROOT / fp), q)
    return img, n

@torch.inference_mode()
def raw_tier(q, B=8):
    path = cache_file(EMB_RUN, "test", q, level="photo")
    if path.exists():
        z = np.load(path, allow_pickle=True)
        assert z["keys"].tolist() == test_df["file_key"].tolist()
        return {k: z[k] for k in z.files}
    recs = test_df.to_dict("records")
    emb, nbytes, found, ious, t0 = [], [], [], [], time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        nxt = pool.map(lambda r: degrade(r["filepath"], q), recs[:B])
        for i in range(0, len(recs), B):
            batch, got = recs[i:i + B], list(nxt)
            if i + B < len(recs):
                nxt = pool.map(lambda r: degrade(r["filepath"], q), recs[i + B:i + 2 * B])
            imgs = [g[0] for g in got]
            boxes = []
            for r, (box, conf) in zip(batch, cropper.detect(imgs)):
                orig = (r["x0"], r["y0"], r["x1"], r["y1"])
                found.append(box is not None)
                ious.append(box_iou(box, orig) if box is not None else np.nan)
                boxes.append(box if box is not None else orig)
            crops = list(pool.map(lambda a: crop_square(a[0], a[1], CROP_SIZE, 0.10), zip(imgs, boxes)))
            x = torch.stack([tf_emb(c) for c in crops]).contiguous(memory_format=torch.channels_last)
            emb.append(MODELS[EMB_RUN].embed(x).float().numpy())
            nbytes += [g[1] for g in got]
            if (i // B) % 20 == 0:
                el = time.time() - t0
                print(f"  {i + len(batch):4d}/{len(recs)} | {el:5.0f}s | ~{el / (i + len(batch)) * (len(recs) - i - len(batch)) / 60:.1f} min left")
    out = {"keys": test_df["file_key"].to_numpy().astype(str), "emb": np.concatenate(emb), "bytes": np.array(nbytes),
           "found": np.array(found), "iou": np.array(ious)}
    np.savez(path, **out)
    return out

rows = []
for q in RAW_TIERS:
    print(f"── full photos at {tier_name(q)}")
    r = raw_tier(q)
    EMB[(EMB_RUN, "test", "photo", q)] = r["emb"]
    m = reid_metrics(r["emb"], test_ids)
    c = cross_reid(r["emb"], EMB[(EMB_RUN, "test", "crop", None)], test_ids)
    rows.append({"run": EMB_RUN, "level": "photo", "quality": tier_name(q),
                 "mean_kB": r["bytes"].mean() / 1024, "original_photo_kB": photo_mb.mean() * 1024,
                 "detection_rate": r["found"].mean(), "median_iou_vs_original": np.nanmedian(r["iou"]),
                 "iou_over_0_5": np.mean(r["iou"][r["found"]] > 0.5),
                 **{k: m[k] for k in ("rank1", "rank5", "mAP", "one_shot_acc")},
                 "cross_rank1": c["rank1"], "cross_one_shot_acc": c["one_shot_acc"]})
photo_results = pd.DataFrame(rows)

jpeg_results = pd.concat([crop_results, photo_results], ignore_index=True)
jpeg_results.to_csv(OUTPUT_DIR / "jpeg_robustness.csv", index=False)
photo_results.round(4)
""")

md("### 4.2 JPEG results")

code(r"""
emb_tab = jpeg_results[jpeg_results["run"] == EMB_RUN].copy()
base = emb_tab[(emb_tab["level"] == "crop") & (emb_tab["quality"] == "original")].iloc[0]
for k in ("rank1", "mAP", "one_shot_acc"):
    emb_tab[f"Δ {k} (pp)"] = (emb_tab[k] - base[k]) * 100
cols = ["level", "quality", "mean_kB", "psnr_dB", "detection_rate", "rank1", "rank5", "mAP", "one_shot_acc",
        "cross_rank1", "cross_one_shot_acc", "Δ rank1 (pp)", "Δ mAP (pp)"]
display(emb_tab[cols].set_index(["level", "quality"]).style.format(
    {**{c: "{:.1%}" for c in ("detection_rate", "rank1", "rank5", "mAP", "one_shot_acc", "cross_rank1", "cross_one_shot_acc")},
     "mean_kB": "{:.1f}", "psnr_dB": "{:.1f}", "Δ rank1 (pp)": "{:+.1f}", "Δ mAP (pp)": "{:+.1f}"}, na_rep="—")
    .set_caption(f"{EMB_RUN}: re-ID of unseen test animals at each JPEG quality"))

if CLS_RUNS:
    ho_tab = crop_results[crop_results["run"].isin(CLS_RUNS)][["run", "quality", "holdout_acc", "holdout_top5"]]
    display(ho_tab.set_index(["run", "quality"]).style.format("{:.1%}")
            .set_caption("Closed-set holdout accuracy (train animals) with JPEG-compressed crops"))
""")

code(r"""
order = [tier_name(q) for q in CROP_TIERS]
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for ax, (metric, title) in zip(axes, [("rank1", "Rank-1"), ("mAP", "mAP"), ("one_shot_acc", "One-shot accuracy")]):
    for level, proto, style in [("crop", metric, "-o"), ("crop", f"cross_{metric}", "--o"),
                                ("photo", metric, "-s"), ("photo", f"cross_{metric}", "--s")]:
        d = emb_tab[emb_tab["level"] == level].set_index("quality")
        if proto not in d or d[proto].isna().all():
            continue
        d = d.reindex([o for o in order if o in d.index])
        ax.plot(d.index, d[proto], style, label=f"{level}, {'cross' if proto.startswith('cross') else 'same'} quality")
    ax.set(title=f"{title} on unseen test animals", xlabel="JPEG quality", ylim=(0, 1.02))
    ax.legend(fontsize=8)
savefig("01_jpeg_reid_vs_quality")

# Embedding drift: cosine similarity between each test image's compressed and original embedding
fig, ax = plt.subplots(figsize=(9, 4))
ref = EMB[(EMB_RUN, "test", "crop", None)]
drift = {f"crop {tier_name(q)}": (EMB[(EMB_RUN, "test", "crop", q)] * ref).sum(1) for q in CROP_TIERS if q is not None}
drift.update({f"photo {tier_name(q)}": (EMB[(EMB_RUN, "test", "photo", q)] * ref).sum(1) for q in RAW_TIERS})
ax.boxplot(list(drift.values()), showfliers=False)
ax.set_xticks(range(1, len(drift) + 1), list(drift.keys()))
ax.set(title="How far compression moves each embedding (cosine similarity to the original)", ylabel="cosine similarity")
plt.xticks(rotation=20)
savefig("02_jpeg_embedding_drift")
pd.DataFrame({k: pd.Series(v).describe()[["mean", "min", "50%"]] for k, v in drift.items()}).T.round(4)
""")

code(r"""
# What the model sees: one test crop at every quality, with a 48×48 zoom where the 8×8 DCT blocks show
r = test_df.iloc[int(np.random.default_rng(SEED).integers(len(test_df)))]
im = Image.open(DATA_ROOT / r["crop_path"]).convert("RGB")
fig, axes = plt.subplots(2, len(CROP_TIERS), figsize=(3.2 * len(CROP_TIERS), 6.6))
for j, q in enumerate(CROP_TIERS):
    out, n = jpeg_roundtrip(im, q)
    axes[0, j].imshow(out)
    axes[0, j].set_title(f"{tier_name(q)}" + ("" if q is None else f"  ({n / 1024:.1f} kB)"), fontsize=9)
    axes[1, j].imshow(out.crop((126, 126, 174, 174)), interpolation="nearest")
    axes[1, j].set_title("centre 48×48, zoomed", fontsize=8)
    for a in axes[:, j]:
        a.axis("off")
fig.suptitle(f"Crop-level compression ({r['animal_id']}, test animal)")
savefig("03_jpeg_crop_examples")

# Full-photo compression, shown on the muzzle region of the decoded photo
img = load_rgb(DATA_ROOT / r["filepath"])
box = tuple(int(v) for v in (r["x0"], r["y0"], r["x1"], r["y1"]))
fig, axes = plt.subplots(1, len(RAW_TIERS) + 1, figsize=(3.6 * (len(RAW_TIERS) + 1), 3.8))
for j, q in enumerate([None] + RAW_TIERS):
    out, n = jpeg_roundtrip(img, q)
    axes[j].imshow(out.crop(box))
    axes[j].set_title(f"photo {tier_name(q)}" + (f"\n{os.path.getsize(DATA_ROOT / r['filepath']) / 2**20:.1f} MB file"
                      if q is None else f"\n{n / 2**20:.2f} MB"), fontsize=9)
    axes[j].axis("off")
fig.suptitle(f"Full-photo compression, muzzle region at full resolution ({img.size[0]}×{img.size[1]} photo)")
savefig("04_jpeg_photo_examples")
""")

md(r"""
## 5. Latency: CPU vs GPU *(Calvin Gacheru — Student B)*

Every timing follows the same rules:
- untimed **warm-up** calls come first, so one-off costs (memory allocation, kernel selection) are excluded
- each call is timed with `time.perf_counter()`
- on a GPU, `torch.cuda.synchronize()` runs before the clock is read, because CUDA calls return before the work finishes
- all models run in `torch.inference_mode()` at fp32

| Measurement | What it covers |
|---|---|
| **Model load time** | Build the network, read the checkpoint and the ImageNet backbone weights, move to the device. Repeated, median reported. |
| **Model alone** | One preprocessed crop in, embedding out (batch 1), and per-image cost in a batch of 16 |
| **End to end** | Read the JPEG → YOLO detection → square crop → CLAHE + unsharp → embedding → match against the registered test animals, per stage, batch 1 |
""")

code(r"""
DEVICES = ["cpu"] + (["cuda"] if HAS_CUDA else [])
if not HAS_CUDA:
    print("No CUDA device on this machine: the GPU rows are empty. Running this section on a CUDA machine "
          "(e.g. Colab with a T4) adds them; every measurement uses the same code.")
xb = torch.stack([transform_for(BEST_RUN)(Image.open(DATA_ROOT / p).convert("RGB"))
                  for p in test_df["crop_path"][:LAT_BATCH]]).contiguous(memory_format=torch.channels_last)

lat_rows = []
for run in RUN_SPEC:
    xr = xb if RUN_SPEC[run]["img_size"] == RUN_SPEC[BEST_RUN]["img_size"] else torch.stack(
        [transform_for(run)(Image.open(DATA_ROOT / p).convert("RGB")) for p in test_df["crop_path"][:LAT_BATCH]]
    ).contiguous(memory_format=torch.channels_last)
    for dev in DEVICES:
        loads = []
        for _ in range(LOAD_REPEATS):
            m, sec = load_model(RUN_SPEC[run], dev)
            loads.append(sec)
        x1, xn = xr[:1].to(dev), xr.to(dev)
        with torch.inference_mode():
            t1 = time_ms(lambda: m.embed(x1), dev, LAT_WARMUP, LAT_ITERS)
            tn = time_ms(lambda: m.embed(xn), dev, 3, 10) / len(xn)
        lat_rows.append({"run": run, "device": dev, "img_size": RUN_SPEC[run]["img_size"],
                         "load_s_median": np.median(loads), "load_s_min": np.min(loads),
                         "batch1_ms_mean": t1.mean(), "batch1_ms_p50": np.median(t1), "batch1_ms_p95": np.percentile(t1, 95),
                         f"batch{len(xn)}_ms_per_image": tn.mean(), "images_per_s": 1000 / tn.mean()})
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()
latency = pd.DataFrame(lat_rows)
latency.to_csv(OUTPUT_DIR / "latency_models.csv", index=False)
latency.round(2)
""")

code(r"""
# CPU threads vs batch-1 latency (best_overall model)
m_best = MODELS[BEST_RUN]
x1 = xb[:1]
thread_rows = []
for t in THREAD_SWEEP:
    torch.set_num_threads(t)
    with torch.inference_mode():
        ms = time_ms(lambda: m_best.embed(x1), "cpu", 5, 20)
    thread_rows.append({"threads": t, "batch1_ms_mean": ms.mean(), "batch1_ms_p95": np.percentile(ms, 95)})
torch.set_num_threads(CPU_THREADS)
threads = pd.DataFrame(thread_rows)
threads.to_csv(OUTPUT_DIR / "latency_threads.csv", index=False)
threads.round(1)
""")

code(r"""
# End to end, per stage, batch 1, on raw test photos
gallery_ids, gallery_T = templates(EMB[(EMB_RUN, "test", "crop", None)], test_ids)
e2e_files = test_df.sample(E2E_IMAGES, random_state=SEED)["filepath"].tolist()
m_emb = MODELS[EMB_RUN]

def e2e_once(fp, det, model, dev):
    t = {}
    s = time.perf_counter(); img = load_rgb(DATA_ROOT / fp); t["decode JPEG"] = time.perf_counter() - s
    s = time.perf_counter(); box, conf = det.detect([img])[0]; t["YOLO detect"] = time.perf_counter() - s
    box = box or (0, 0, img.size[0], img.size[1])
    s = time.perf_counter(); crop = crop_square(img, box, CROP_SIZE, 0.10); t["crop 300×300"] = time.perf_counter() - s
    s = time.perf_counter(); x = tf_emb(crop)[None].contiguous(memory_format=torch.channels_last).to(dev); t["CLAHE + unsharp + tensor"] = time.perf_counter() - s
    s = time.perf_counter()
    with torch.inference_mode():
        e = model.embed(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    t["embed"] = time.perf_counter() - s
    s = time.perf_counter(); _ = gallery_ids[np.argmax(gallery_T @ e.float().cpu().numpy()[0])]; t["match"] = time.perf_counter() - s
    return {k: v * 1000 for k, v in t.items()}

e2e_rows = []
for dev in DEVICES:
    det = cropper if dev == "cpu" else MuzzleCropper(week2["yolo_weights"], conf=0.25, imgsz=week2["yolo_imgsz"],
                                                     size=CROP_SIZE, pad=0.10, device=0)
    model = m_emb if dev == "cpu" else load_model(RUN_SPEC[EMB_RUN], "cuda")[0]
    for i, fp in enumerate(e2e_files):
        r = e2e_once(fp, det, model, dev)
        if i >= 3:                                         # first 3 photos are warm-up
            e2e_rows.append({"device": dev, **r})
e2e = pd.DataFrame(e2e_rows)
e2e["total"] = e2e.drop(columns="device").sum(1)
e2e_summary = e2e.groupby("device").agg(["mean", "median"]).round(1)
e2e_summary.to_csv(OUTPUT_DIR / "latency_end_to_end.csv")
display(e2e_summary)

stages = [c for c in e2e.columns if c not in ("device", "total")]
means = e2e.groupby("device")[stages].mean()
fig, ax = plt.subplots(figsize=(10, 1.6 + 0.8 * len(means)))
left = np.zeros(len(means))
for st, col in zip(stages, plt.cm.tab10.colors):
    ax.barh(means.index, means[st], left=left, color=col, label=st)
    left += means[st].to_numpy()
ax.set(xlabel="ms per photo (mean)", title=f"End-to-end latency per stage ({len(e2e_files) - 3} raw test photos, batch 1)")
ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.35))
savefig("05_latency_end_to_end")
""")

md(r"""
## 6. t-SNE of the embeddings *(Calvin Gacheru — Student B)*

t-SNE maps the embeddings of animals that no model was trained on (val and test) to 2-D. The learned embedding is shown next to the plain ImageNet backbone features from Week 2, so the effect of training is visible.

t-SNE preserves local neighbourhoods but not distances between clusters, so the plot is read qualitatively. Separation is measured in the original embedding space with the **silhouette score** (cosine distance):
- \+1: every image is much closer to its own animal than to any other
- 0: clusters overlap
- negative: images sit closer to other animals than to their own
""")

code(r"""
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, silhouette_samples

val_emb = crop_tier(val_df, "val", None, [EMB_RUN])[EMB_RUN]["emb"]
test_emb = EMB[(EMB_RUN, "test", "crop", None)]

def l2n(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)

feat_name = f"{RUN_SPEC[EMB_RUN]['arch']}_{'enhanced' if RUN_SPEC[EMB_RUN]['enhance'] else 'raw'}"
z = np.load(week2["feature_cache"][feat_name])
index = {k: i for i, k in enumerate(z["keys"])}
imnet = {"test": l2n(z["feats"][[index[k] for k in test_df["file_key"]]]),
         "val": l2n(z["feats"][[index[k] for k in val_df["file_key"]]])}
learned_name = f"{EMB_RUN} ({test_emb.shape[1]}-d)"
spaces = {f"ImageNet {feat_name} ({imnet['test'].shape[1]}-d)": imnet, learned_name: {"test": test_emb, "val": val_emb}}

sep_rows = []
for name, d in spaces.items():
    for s, ids in (("test", test_ids), ("val", val_ids)):
        sep_rows.append({"space": name, "split": s, "silhouette_cosine": silhouette_score(d[s], ids, metric="cosine"),
                         "rank1": reid_metrics(d[s], ids)["rank1"]})
separation = pd.DataFrame(sep_rows)
separation.to_csv(OUTPUT_DIR / "tsne_separation.csv", index=False)
display(separation.round(3))

def tsne(X):
    return TSNE(n_components=2, perplexity=TSNE_PERPLEXITY, init="pca", metric="cosine", random_state=SEED).fit_transform(X)

t0 = time.time()
proj = {name: tsne(d["test"]) for name, d in spaces.items()}
both = np.concatenate([test_emb, val_emb])
proj_both = tsne(both)
print(f"t-SNE in {time.time() - t0:.0f}s")
""")

code(r"""
palette = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors) + list(plt.cm.tab20c.colors)
uniq_test = np.unique(test_ids)
colour = {a: palette[i % len(palette)] for i, a in enumerate(uniq_test)}
sim = test_emb @ test_emb.T
np.fill_diagonal(sim, -np.inf)
miss = test_ids[sim.argmax(1)] != test_ids                     # rank-1 failures of the learned embedding

fig, axes = plt.subplots(1, 2, figsize=(18, 8.5))
for ax, (name, P) in zip(axes, proj.items()):
    for a in uniq_test:
        k = test_ids == a
        ax.scatter(P[k, 0], P[k, 1], s=14, color=colour[a], alpha=0.85)
        ax.annotate(a, P[k].mean(0), fontsize=7, ha="center", va="center", weight="bold",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.6))
    if name == learned_name:
        ax.scatter(P[miss, 0], P[miss, 1], s=40, marker="x", color="black", label=f"rank-1 miss ({miss.sum()})")
        ax.legend(loc="lower right")
    sil = separation[(separation["space"] == name) & (separation["split"] == "test")]["silhouette_cosine"].iloc[0]
    ax.set(title=f"{name}\nsilhouette {sil:.3f}", xticks=[], yticks=[])
fig.suptitle(f"t-SNE of {len(test_ids)} images of {len(uniq_test)} unseen test animals (colour = animal_id)")
savefig("06_tsne_test_imagenet_vs_learned")

fig, ax = plt.subplots(figsize=(11, 9))
ids_both = np.concatenate([test_ids, val_ids])
is_test = np.arange(len(ids_both)) < len(test_ids)
all_ids = np.unique(ids_both)
col_both = {a: palette[i % len(palette)] for i, a in enumerate(all_ids)}
for a in all_ids:
    k = ids_both == a
    ax.scatter(proj_both[k, 0], proj_both[k, 1], s=12, color=col_both[a], marker="o" if is_test[k][0] else "^", alpha=0.85)
ax.scatter([], [], marker="o", color="gray", label=f"test animals ({len(uniq_test)})")
ax.scatter([], [], marker="^", color="gray", label=f"val animals ({len(np.unique(val_ids))})")
ax.legend()
ax.set(title=f"t-SNE of the learned embedding: val + test animals ({len(all_ids)} cows, none seen in training)",
       xticks=[], yticks=[])
savefig("07_tsne_val_test_learned")
""")

code(r"""
# Which animals separate worst? Per-animal mean silhouette vs number of images
s = silhouette_samples(test_emb, test_ids, metric="cosine")
per_animal = pd.DataFrame({"animal_id": test_ids, "silhouette": s, "rank1_miss": miss}).groupby("animal_id").agg(
    images=("silhouette", "size"), silhouette=("silhouette", "mean"), rank1_misses=("rank1_miss", "sum")
).sort_values("silhouette")
per_animal.to_csv(OUTPUT_DIR / "tsne_per_animal_silhouette.csv")
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(per_animal["images"], per_animal["silhouette"], color="#4C72B0")
for a, r in per_animal.head(5).iterrows():
    ax.annotate(a, (r["images"], r["silhouette"]), fontsize=8)
ax.axhline(0, color="gray", lw=0.8)
ax.set(xlabel="images of the animal", ylabel="mean silhouette", title="Cluster quality per test animal (learned embedding)")
savefig("08_silhouette_per_animal")
per_animal.head(8).round(3)
""")

md(r"""
## 7. Live demo: register a new cow, then identify it *(both)*

This is the deployment workflow, run from **raw photographs** through the whole pipeline (YOLO → crop → CLAHE + unsharp → embedding):
1. **Register:** each cow is enrolled from 3 photos. Its template is the mean of their embeddings.
2. **Identify:** a new photo is matched to the most similar template by cosine similarity.
3. **Reject unknown cows:** if even the best match is below a threshold, the answer is "unknown cow".

The threshold is chosen on **val animals** at the equal-error point, where the share of genuine queries rejected equals the share of unregistered cows accepted. It is then applied unchanged to the test animals.
""")

code(r"""
val_scores = enrolment_scores(val_emb, val_ids, N_ENROLL, trials=5, seed=SEED)
THRESHOLD, val_eer = eer_threshold(val_scores["genuine"], val_scores["impostor"])
test_scores = enrolment_scores(test_emb, test_ids, N_ENROLL, trials=5, seed=SEED)
open_set = pd.DataFrame({"val (threshold chosen here)": open_set_rates(val_scores, THRESHOLD),
                         "test (reported)": open_set_rates(test_scores, THRESHOLD)}).T
open_set["threshold"] = THRESHOLD
print(f"Threshold {THRESHOLD:.3f} (val equal-error rate {val_eer:.1%})")
open_set.to_csv(OUTPUT_DIR / "open_set_test.csv")
display(open_set.style.format({"closed_set_top1": "{:.1%}", "true_accept_rate": "{:.1%}",
                               "false_accept_rate": "{:.1%}", "threshold": "{:.3f}"}))

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
for ax, (name, sc) in zip(axes, (("val", val_scores), ("test", test_scores))):
    ax.hist(sc["genuine"], bins=50, alpha=0.6, density=True, label="own cow's template (genuine)", color="#55A868")
    ax.hist(sc["impostor"], bins=50, alpha=0.6, density=True, label="best other cow (unregistered)", color="#C44E52")
    ax.axvline(THRESHOLD, color="black", ls="--", label=f"threshold {THRESHOLD:.2f}")
    ax.set(title=f"{name} animals, {N_ENROLL} photos registered per cow", xlabel="cosine similarity")
axes[0].legend(fontsize=8)
savefig("09_open_set_scores")
""")

code(r"""
# Register every test cow from N_ENROLL raw photos, except one that is kept back as an "unknown" cow
rng = np.random.default_rng(SEED)
ident = MuzzleIdentifier(cropper, m_emb, tf_emb, device="cpu", threshold=THRESHOLD)
photos = test_df.groupby("animal_id")["filepath"].apply(lambda s: list(rng.permutation(s.tolist())))
UNKNOWN_COW = str(rng.choice(sorted(photos.index)))
t0 = time.time()
for aid, files in photos.items():
    if aid != UNKNOWN_COW:
        ident.register(aid, [load_rgb(DATA_ROOT / f) for f in files[:N_ENROLL]])
print(f"Registered {len(ident.gallery)} cows from {N_ENROLL} raw photos each in {time.time() - t0:.0f}s; "
      f"{UNKNOWN_COW} is not registered")

def show_result(img, res, title):
    fig, axes = plt.subplots(1, 2 + len(res["top_k"]), figsize=(3.3 * (2 + len(res["top_k"])), 3.6))
    small = img.copy(); small.thumbnail((800, 800)); s = small.size[0] / img.size[0]
    axes[0].imshow(small)
    b = [v * s for v in res["box"]]
    axes[0].add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="red", lw=2))
    axes[0].set_title(f"query photo (YOLO conf {res['conf']:.2f})", fontsize=9)
    axes[1].imshow(res["crop"]); axes[1].set_title("muzzle crop", fontsize=9)
    for j, (aid, sc) in enumerate(res["top_k"]):
        axes[2 + j].imshow(ident.gallery_crops[aid][0])
        axes[2 + j].set_title(f"#{j + 1} {aid}  sim {sc:.3f}", fontsize=9,
                              color="green" if (j == 0 and res["accepted"]) else "black")
    for a in axes:
        a.axis("off")
    fig.suptitle(f"{title} → answer: {res['animal_id']}" + ("" if res["accepted"] else f" (best {res['similarity']:.3f} < {THRESHOLD:.3f})"))
    savefig("10_demo_" + title.split(":")[0].lower().replace(" ", "_"))

known = str(rng.choice([a for a in photos.index if a != UNKNOWN_COW and len(photos[a]) > N_ENROLL]))
img = load_rgb(DATA_ROOT / photos[known][N_ENROLL])
show_result(img, ident.identify(img), f"Registered cow: a new photo of {known}")
img = load_rgb(DATA_ROOT / photos[UNKNOWN_COW][0])
show_result(img, ident.identify(img), f"Unknown cow: a photo of {UNKNOWN_COW}, never registered")
""")

code(r"""
# Every registered cow queried with one photo it was not registered with; every photo of the unknown cow
rows, t0 = [], time.time()
for aid, files in photos.items():
    queries = files if aid == UNKNOWN_COW else files[N_ENROLL:N_ENROLL + 1]
    for f in queries:
        r = ident.identify(load_rgb(DATA_ROOT / f))
        rows.append({"true": aid, "registered": aid != UNKNOWN_COW, "answer": r["animal_id"], "similarity": r["similarity"]})
demo = pd.DataFrame(rows)
reg, unk = demo[demo["registered"]], demo[~demo["registered"]]
demo_summary = {"registered_queries": len(reg), "identified_correctly": float((reg["answer"] == reg["true"]).mean()),
                "unknown_cow_queries": len(unk), "unknown_cow_rejected": float((unk["answer"] == "unknown").mean()),
                "seconds_per_query": (time.time() - t0) / len(demo)}
demo.to_csv(OUTPUT_DIR / "demo_queries.csv", index=False)
pd.Series(demo_summary).to_frame("end-to-end demo on raw test photos")
""")

code(r"""
# Live demo: register a new cow from a folder of photos and/or identify any photo (set in §1)
if NEW_COW_DIR:
    files = sorted(p for p in Path(NEW_COW_DIR).iterdir() if p.suffix.lower() in config.IMG_EXTS)
    assert files, f"no images in {NEW_COW_DIR}"
    ident.register(NEW_COW_ID, [load_rgb(p) for p in files])
    print(f"Registered {NEW_COW_ID} from {len(files)} photos")
if QUERY_IMAGE:
    img = load_rgb(QUERY_IMAGE)
    show_result(img, ident.identify(img), f"Live query: {Path(QUERY_IMAGE).name}")
if not (NEW_COW_DIR or QUERY_IMAGE):
    print("Set NEW_COW_DIR and/or QUERY_IMAGE in §1 and re-run this cell to try your own photos.")
""")

md("## 8. Results summary for the final report")

code(r"""
def pick(level, q, col):
    d = jpeg_results[(jpeg_results["run"] == EMB_RUN) & (jpeg_results["level"] == level) & (jpeg_results["quality"] == q)]
    return float(d[col].iloc[0]) if len(d) else None

summary = {
    "models": {r: RUN_SPEC[n] | {"run": n} for r, n in ROLE.items()},
    "jpeg_test_reid": {f"{lvl}_{tier_name(q)}": {k: pick(lvl, tier_name(q), k) for k in
                       ("rank1", "mAP", "one_shot_acc", "cross_rank1")}
                       for lvl, tiers in (("crop", CROP_TIERS), ("photo", RAW_TIERS)) for q in tiers},
    "jpeg_holdout_acc": ({f"{r['run']}_{r['quality']}": r["holdout_acc"] for _, r in crop_results.iterrows()
                          if not pd.isna(r.get("holdout_acc"))} if CLS_RUNS else None),
    "latency": latency.to_dict("records"),
    "end_to_end_ms_mean": e2e.groupby("device")["total"].mean().round(1).to_dict(),
    "separation": separation.to_dict("records"),
    "open_set": {"threshold": THRESHOLD, "val_eer": val_eer, **open_set.loc["test (reported)"].drop("threshold").to_dict()},
    "demo": demo_summary,
    "machine": {"cpu_threads": CPU_THREADS, "cuda": torch.cuda.get_device_name(0) if HAS_CUDA else None,
                "torch": torch.__version__},
}
(OUTPUT_DIR / "week4_summary.json").write_text(json.dumps(summary, indent=2, default=float))

headline = pd.DataFrame({
    "test rank-1, original crops": [pick("crop", "original", "rank1")],
    "test rank-1, photo Q25": [pick("photo", "Q25", "rank1")],
    "test rank-1, crop Q25": [pick("crop", "Q25", "rank1")],
    "CPU ms/image (batch 1)": [latency.query("run == @BEST_RUN and device == 'cpu'")["batch1_ms_mean"].iloc[0]],
    "GPU ms/image (batch 1)": [latency.query("run == @BEST_RUN and device == 'cuda'")["batch1_ms_mean"].iloc[0] if HAS_CUDA else np.nan],
    "end-to-end CPU ms/photo": [e2e.query("device == 'cpu'")["total"].mean()],
    "silhouette (learned, test)": [separation.query("space == @learned_name and split == 'test'")["silhouette_cosine"].iloc[0]],
    "open-set TAR / FAR (test)": [f"{open_set.loc['test (reported)', 'true_accept_rate']:.1%} / "
                                  f"{open_set.loc['test (reported)', 'false_accept_rate']:.1%}"],
}, index=[EMB_RUN]).T
headline.to_csv(OUTPUT_DIR / "headline_results.csv")
print("Week 4 outputs in", OUTPUT_DIR.relative_to(config.PROJECT_ROOT))
for p in sorted(OUTPUT_DIR.rglob("*")):
    if p.is_file():
        print(f"  {str(p.relative_to(OUTPUT_DIR)):45s} {p.stat().st_size / 1024:8.1f} KB")
headline
""")

if FINDINGS.exists():
    md(FINDINGS.read_text())

md(r"""
### Week 4 checklist
- [ ] JPEG robustness table (`jpeg_robustness.csv`) and figures `01`–`04`, with crop-level vs full-photo compression discussed in the report *(Lesala — A)*
- [ ] Latency tables (`latency_models.csv`, `latency_threads.csv`, `latency_end_to_end.csv`) and figure `05`. If no GPU numbers were measured, state that in the report *(Calvin — B)*
- [ ] t-SNE figures `06`–`08` and the silhouette scores (`tsne_separation.csv`) *(Calvin — B)*
- [ ] Demo figures `10_*` and the open-set threshold results (`open_set_test.csv`, figure `09`) *(both)*
- [ ] Final report built from `week4_summary.json` / `headline_results.csv` and the Week 1–3 tables, with the A/B task division documented *(both)*

### Notes for the final report
- **Compute constraint.** Everything after Week 1 ran on a 4-core CPU with no GPU. State the deviations this forced: frozen-backbone feature caching, one partial fine-tune, and smaller detector and input sizes.
- **Evaluation protocol.** The split is 70/15/15 by animal, replacing the brief's 70/30. Closed-set accuracy is measured on held-out images of train animals, and re-ID on animals never seen in training. Models and thresholds are chosen on val animals only, and the test animals are reported once.
- **Deployment answer.** The demo's open-set numbers (true-accept and false-accept rates at the val-chosen threshold) are what a farm would experience when registering cows from three photos.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "mpala", "display_name": "Python 3.11 (mpala)", "language": "python"},
                  "language_info": {"name": "python", "version": "3.11"}}
out = ROOT / "Week4_Robustness_Latency_Demo.ipynb"
nbf.write(nb, out)
print("wrote", out)
