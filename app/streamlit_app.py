"""MPALA muzzle ID: upload a photo of a cow's muzzle and find out which registered cow it is.

Run:  uv run streamlit run app/streamlit_app.py

Pipeline (the same one Week 4 evaluates): photo -> YOLO muzzle box -> square crop -> CLAHE + unsharp
-> 128-d embedding (Week 3 model `embedding_128d`) -> cosine similarity to each registered cow's mean embedding.
A match below the threshold is answered "unknown cow". The threshold defaults to the equal-error-rate threshold
Week 4 chose on validation animals.

The herd register is kept on disk in <DATA_ROOT>/app_registry/<animal_id>/ (emb.npy + photo thumbnails),
so registered cows survive restarts.
"""
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageOps

from mpala.config import DATA_ROOT, OUTPUT_ROOT
from mpala.muzzle_infer import MuzzleIdentifier, load_model, resolve
from mpala.muzzle_preprocess import build_transform
from mpala.muzzle_roi import MuzzleCropper

REGISTRY = DATA_ROOT / "app_registry"
SELECTED = OUTPUT_ROOT / "week3" / "selected_models.json"
WEEK2 = OUTPUT_ROOT / "week2" / "week2_selection.json"
WEEK4 = OUTPUT_ROOT / "week4" / "week4_summary.json"
FALLBACK_THRESHOLD = 0.70  # used only until Week 4 has written its threshold

try:  # standalone run; inside app/presentation.py the page config is already set
    st.set_page_config(page_title="MPALA Muzzle ID", layout="wide")
except Exception:
    pass


# ---------------------------------------------------------------- model + register
@st.cache_resource(show_spinner="Loading the detector and the embedding model…")
def load_pipeline():
    for f in (SELECTED, WEEK2):
        if not f.exists():
            st.error(f"Missing {f}. Run Weeks 2 and 3 first.")
            st.stop()
    sel, w2 = json.loads(SELECTED.read_text()), json.loads(WEEK2.read_text())
    spec = dict(sel["embedding_128d"], checkpoint=str(resolve(sel["embedding_128d"]["checkpoint"], DATA_ROOT)))
    model, _ = load_model(spec, device="cpu")
    transform = build_transform(spec["img_size"], enhance=spec["enhance"], params=sel["preprocess"])
    cropper = MuzzleCropper(w2["yolo_weights"], conf=0.25, imgsz=w2["yolo_imgsz"], size=sel["crop_size"],
                            pad=0.10, device="cpu")
    ident = MuzzleIdentifier(cropper, model, transform, device="cpu")
    for d in sorted(REGISTRY.glob("*/emb.npy")):
        ident.gallery[d.parent.name] = np.load(d)
    return ident, spec


def default_threshold():
    try:
        return float(json.loads(WEEK4.read_text())["open_set"]["threshold"]), "Week 4 (val equal-error rate)"
    except Exception:
        return FALLBACK_THRESHOLD, "provisional: Week 4 has not written its threshold yet"


def open_photo(upload) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(upload.getvalue()))).convert("RGB")


def save_cow(ident, animal_id, images, crops=None):
    """Register (or add photos to) a cow and persist it."""
    animal_id = animal_id.strip()
    emb, new_crops, _, confs = ident.embed_images(images)
    folder = REGISTRY / animal_id
    folder.mkdir(parents=True, exist_ok=True)
    old = ident.gallery.get(animal_id)
    emb = emb if old is None else np.vstack([old, emb])
    ident.gallery[animal_id] = emb
    np.save(folder / "emb.npy", emb)
    start = len(list(folder.glob("crop_*.jpg")))
    for i, c in enumerate(crops or new_crops):
        c.resize((150, 150)).save(folder / f"crop_{start + i:03d}.jpg", quality=90)
    return confs


def delete_cow(ident, animal_id):
    ident.unregister(animal_id)
    shutil.rmtree(REGISTRY / animal_id, ignore_errors=True)


def draw_box(img, box, ok):
    out = img.copy()
    if box is not None:
        w = max(4, img.width // 150)
        ImageDraw.Draw(out).rectangle(box, outline=(30, 180, 60) if ok else (230, 140, 0), width=w)
    out.thumbnail((700, 700))
    return out


ident, spec = load_pipeline()
thr_default, thr_source = default_threshold()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("MPALA Muzzle ID")
    st.caption("Identify cattle from a close-up photo of the muzzle print.")
    threshold = st.slider("Match threshold (cosine similarity)", 0.0, 1.0, round(thr_default, 3), 0.005,
                          help="A best match below this is reported as an unknown cow. Higher = fewer false "
                               "matches, but more genuine cows rejected.")
    st.caption(f"Default {thr_default:.3f}: {thr_source}.")
    ident.threshold = threshold
    st.divider()
    st.metric("Registered cows", len(ident.gallery))
    st.caption(f"Model: {spec['run']} · {spec['arch']} · {spec['img_size']} px · "
               f"{spec.get('embed_dim', 128)}-d embedding")
    with st.expander("Photo tips"):
        st.markdown("- Fill the frame with the muzzle, nostrils included.\n"
                    "- Hold the phone square to the nose, in focus.\n"
                    "- Wipe off mud or feed if you can.\n"
                    "- Avoid strong glare and deep shadow.")

tab_id, tab_reg, tab_herd = st.tabs(["Identify", "Register a cow", "Herd"])

# ---------------------------------------------------------------- identify
with tab_id:
    st.subheader("Who is this cow?")
    if not ident.gallery:
        st.info("No cows are registered yet. Register some in the **Register a cow** or **Herd** tab first.")
    up = st.file_uploader("Upload a muzzle photo", type=["jpg", "jpeg", "png", "webp"], key="query")
    if up and ident.gallery:
        img = open_photo(up)
        with st.spinner("Detecting the muzzle and matching…"):
            res = ident.identify(img, top_k=min(5, len(ident.gallery)))
        found = res["conf"] > 0
        c1, c2, c3 = st.columns([2, 1, 2])
        with c1:
            st.image(draw_box(img, res["box"], found),
                     caption=f"Muzzle found (confidence {res['conf']:.2f})" if found
                     else "No muzzle detected: used the centre of the photo")
        with c2:
            st.image(res["crop"], caption="Crop used for matching")
        with c3:
            if res["accepted"]:
                st.success(f"### This is cow **{res['animal_id']}**\nsimilarity {res['similarity']:.3f}")
                thumbs = sorted((REGISTRY / res["animal_id"]).glob("crop_*.jpg"))[:4]
                if thumbs:
                    st.image([str(t) for t in thumbs], width=90, caption=["registered"] * len(thumbs))
            else:
                st.warning(f"### Unknown cow\nBest match **{res['top_k'][0][0]}** is only "
                           f"{res['similarity']:.3f}, below the threshold {threshold:.3f}.")
            if not found:
                st.caption("Without a detected muzzle the result is unreliable. Try a closer, sharper photo.")
            top = pd.DataFrame(res["top_k"], columns=["cow", "similarity"])
            top["above threshold"] = top["similarity"] >= threshold
            st.dataframe(top, hide_index=True, width="stretch")

        with st.expander("Wrong or unknown? Add this photo to a cow"):
            target = st.text_input("Cow ID", value="" if not res["accepted"] else res["animal_id"], key="fix_id")
            if st.button("Add photo to this cow", disabled=not target.strip()):
                save_cow(ident, target, [img])
                st.success(f"Added to {target.strip()}. It now has {len(ident.gallery[target.strip()])} photos.")

# ---------------------------------------------------------------- register
with tab_reg:
    st.subheader("Register a new cow, or add photos to one")
    st.caption("Use 3 or more photos taken from slightly different angles. In Week 4, registering from "
               "3 photos was far more reliable than from 1.")
    new_id = st.text_input("Cow ID (ear tag or name)", key="new_id")
    ups = st.file_uploader("Muzzle photos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
                           key="enrol")
    if ups:
        st.image([open_photo(u).resize((160, 160)) for u in ups], width=110)
    exists = new_id.strip() in ident.gallery
    if exists:
        st.info(f"{new_id.strip()} is already registered; these photos will be added to it.")
    if st.button("Register", type="primary", disabled=not (new_id.strip() and ups)):
        with st.spinner("Embedding photos…"):
            confs = save_cow(ident, new_id, [open_photo(u) for u in ups])
        missed = sum(c == 0 for c in confs)
        st.success(f"Registered **{new_id.strip()}** with {len(ident.gallery[new_id.strip()])} photos.")
        if missed:
            st.warning(f"No muzzle was detected in {missed} photo(s); the centre of the photo was used.")

# ---------------------------------------------------------------- herd
with tab_herd:
    st.subheader("Registered herd")
    if ident.gallery:
        for aid in sorted(ident.gallery):
            c1, c2, c3 = st.columns([1, 5, 1])
            c1.markdown(f"**{aid}**  \n{len(ident.gallery[aid])} photos")
            thumbs = sorted((REGISTRY / aid).glob("crop_*.jpg"))[:8]
            if thumbs:
                c2.image([str(t) for t in thumbs], width=70)
            if c3.button("Delete", key=f"del_{aid}"):
                delete_cow(ident, aid)
                st.rerun()
    else:
        st.caption("Empty.")

    st.divider()
    st.subheader("Load cows from the project dataset")
    st.caption("Registers dataset cows from their existing 300×300 muzzle crops (YOLO is skipped because the "
               "crops already exist). Choose **test** to demo on cows the model never saw in training.")
    manifest = OUTPUT_ROOT / "week2" / "crops_manifest.csv"
    if manifest.exists():
        man = pd.read_csv(manifest, dtype={"animal_id": str})
        split = st.selectbox("Which animals", ["test", "val", "train", "all"])
        n_photos = st.slider("Photos per cow to register", 1, 10, 3)
        hold_out = st.checkbox("Leave the remaining photos unregistered so you can upload them as queries", value=True)
        rows = man if split == "all" else man[man["split"] == split]
        st.caption(f"{rows['animal_id'].nunique()} cows · about "
                   f"{rows['animal_id'].nunique() * n_photos * 0.15 / 60:.1f} min on this CPU.")
        if st.button("Load these cows"):
            bar = st.progress(0.0)
            groups = list(rows.groupby("animal_id"))
            rng = np.random.default_rng(42)
            for i, (aid, g) in enumerate(groups):
                paths = list(rng.permutation(g["crop_path"].tolist()))[:n_photos]
                crops = [Image.open(DATA_ROOT / p).convert("RGB") for p in paths]
                x = torch.stack([ident.transform(c) for c in crops])
                with torch.inference_mode():
                    emb = ident.model.embed(x).float().numpy()
                folder = REGISTRY / aid
                folder.mkdir(parents=True, exist_ok=True)
                ident.gallery[aid] = emb
                np.save(folder / "emb.npy", emb)
                for j, c in enumerate(crops):
                    c.resize((150, 150)).save(folder / f"crop_{j:03d}.jpg", quality=90)
                bar.progress((i + 1) / len(groups), text=f"{aid} ({i + 1}/{len(groups)})")
            st.success(f"Loaded {len(groups)} cows.")
            if hold_out:
                st.info(f"Query photos for these cows are in {DATA_ROOT / 'by_animal'}/<cow id>/. Photos other "
                        f"than the {n_photos} registered ones are genuine unseen queries.")
    if ident.gallery and st.button("Clear the whole register", type="secondary"):
        for aid in list(ident.gallery):
            delete_cow(ident, aid)
        st.rerun()
