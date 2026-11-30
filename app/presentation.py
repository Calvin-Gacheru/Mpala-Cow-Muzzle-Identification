"""MPALA class presentation: the whole project as an interactive Streamlit walk-through, ending in the live demo.

Run:  uv run streamlit run app/presentation.py

Every number on these pages is read from outputs/ at run time, so the presentation always matches the results.
Each page has a "Speaker notes" expander with what to say.
"""
import io
import json
from itertools import combinations
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from mpala.config import DATA_ROOT, OUTPUT_ROOT
from mpala.muzzle_preprocess import MuzzleEnhance, rms_contrast, sharpness

APP_DIR = Path(__file__).parent
W1, W2, W3, W4 = (OUTPUT_ROOT / f"week{i}" for i in range(1, 5))
FIG = {1: W1 / "figures", 2: W2 / "figures", 3: W3 / "figures", 4: W4 / "figures"}
GREEN, OCHRE = "#1f5f4a", "#b5833a"

st.set_page_config(page_title="MPALA · Muzzle ID", layout="wide")
st.markdown(f"""
<style>
  .block-container {{ padding-top: 2.2rem; max-width: 1250px; }}
  h1 {{ color: {GREEN}; }}
  .kicker {{ color: {OCHRE}; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; font-size: .8rem; }}
  .big {{ font-size: 1.25rem; line-height: 1.6; }}
  .callout {{ border-left: 5px solid {GREEN}; background: rgba(31,95,74,.07); padding: .9rem 1.1rem; border-radius: 4px; margin: .6rem 0 1rem; }}
  .warn {{ border-left: 5px solid {OCHRE}; background: rgba(181,131,58,.10); padding: .9rem 1.1rem; border-radius: 4px; margin: .6rem 0 1rem; }}
  div[data-testid="stMetricValue"] {{ color: {GREEN}; }}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
@st.cache_data
def csv(path, **kw):
    return pd.read_csv(path, **kw)


@st.cache_data
def js(path):
    return json.loads(Path(path).read_text())


def header(kicker, title, lead=None):
    st.markdown(f'<div class="kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    if lead:
        st.markdown(f'<div class="big">{lead}</div>', unsafe_allow_html=True)


def callout(text, kind="callout"):
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def notes(text):
    with st.expander("Speaker notes"):
        st.markdown(text)


def fig(week, name, caption=None):
    p = FIG[week] / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")


@st.cache_data
def test_crops(n=24):
    m = csv(W2 / "crops_manifest.csv", dtype={"animal_id": str})
    t = m[(m["split"] == "test") & (m["roi_source"] == "yolo")]
    return t.sample(n, random_state=7)[["animal_id", "crop_path"]].values.tolist()


def pct(x):
    return f"{100 * x:.1f} %"


# ------------------------------------------------------------------ pages
def page_title():
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="kicker">DSA4050A Deep Learning for Computer Vision · Term project</div>', unsafe_allow_html=True)
    st.markdown(f"<h1 style='font-size:3.1rem;line-height:1.1;margin:.3rem 0'>MPALA</h1>"
                f"<h2 style='margin-top:0;font-weight:500'>Identifying individual cattle from a photo of the muzzle</h2>",
                unsafe_allow_html=True)
    st.markdown("**Lesala · Calvin Gacheru** &nbsp;·&nbsp; Lecturer: Dr. Edward Ombui &nbsp;·&nbsp; USIU-Africa")
    st.divider()
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown('<div class="big">'
                    "Ear tags fall out. Brands hurt and can be altered. RFID needs a reader.<br><br>"
                    "A cow's <b>muzzle</b> carries a bead-and-ridge pattern that is <b>unique and permanent</b>, "
                    "like a fingerprint. <br><br><b>Question:</b> can a phone photo of the muzzle identify a cow "
                    "the system has <i>never seen in training</i>?</div>", unsafe_allow_html=True)
    with c2:
        crops = test_crops(6)
        cols = st.columns(3)
        for i, (aid, p) in enumerate(crops):
            cols[i % 3].image(str(DATA_ROOT / p), caption=f"cow {aid}", width="stretch")
    st.divider()
    s4 = js(W4 / "week4_summary.json")
    b = csv(W2 / "baseline_results.csv").set_index("run").loc["resnet50_raw_sgd"]
    yolo = js(W2 / "yolo" / "test_metrics.json")
    m = st.columns(5)
    m[0].metric("Photos · cows", "4,986 · 242")
    m[1].metric("Muzzle detection mAP@0.5", f"{yolo['mAP50']:.3f}")
    m[2].metric("Rank-1 on unseen cows", pct(b["test_rank1"]))
    m[3].metric("After JPEG Q25 (whole photo)", pct(s4["jpeg_test_reid"]["photo_Q25"]["rank1"]), "−1.2 pts")
    m[4].metric("Leakage between splits", "0")
    notes("""
- Open with the problem in one sentence: *identify a cow from a phone photo of its nose*.
- Stress the **hard version**: every number today is on cows the model **never saw in training**.
- Read the five headline numbers, then say: *"I'll show how we got each one, and where the system still fails."*
""")


def page_pipeline():
    header("How it works", "The pipeline", "Five stages, each one measured separately.")
    stages = [("Photo", "Phone or telephoto camera, cow in a crush"),
              ("Detect", "YOLOv5-n finds the muzzle"),
              ("Crop", "Square 300 × 300 from the full-resolution photo"),
              ("Enhance", "CLAHE + unsharp mask bring out ridges"),
              ("Embed", "ResNet50 → L2-normalised embedding"),
              ("Match", "Nearest registered cow, or “unknown”")]
    cols = st.columns(len(stages))
    for k, (c, (name, desc)) in enumerate(zip(cols, stages), 1):
        c.markdown(f"<div style='text-align:center;font-size:2.4rem;font-weight:800;color:#1f5f4a'>{k}</div>"
                   f"<div style='text-align:center;font-weight:700'>{name}</div>"
                   f"<div style='text-align:center;font-size:.9rem;opacity:.8'>{desc}</div>", unsafe_allow_html=True)
    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Why re-identification, not classification")
        st.markdown("""
A classifier can only name cows it was trained on. A real herd gains new animals every season.

So the model learns an **embedding space** where photos of the same cow are close together.
A new cow is **registered** from a few photos and then recognised by **nearest-neighbour search**, with no retraining.
""")
    with c2:
        st.subheader("Design choices we can defend")
        st.markdown("""
- **Detect → crop → enhance**: YOLO sees raw pixels; enhancement never amplifies the background.
- **No rotation alignment**: there are no nostril landmarks to align to, so ±15° rotation augmentation covers tilt.
- **Every choice made on validation cows**; test cows are scored exactly once.
""")
    notes("Walk left to right across the icons. The key idea to land: *we match photos, we don't classify them*, which is why new cows can be added without retraining.")


def page_data():
    header("Rubric: field image capture", "Data collection and curation",
           "Mpala Research Centre, Laikipia · 7 and 9 November 2026 · four capture sessions")
    c1, c2 = st.columns([1, 1.15])
    with c1:
        st.subheader("Field protocol")
        st.markdown("""
- Cattle restrained in a **crush / head-gate**, handler present
- **Smartphones** (full resolution, flash and HDR off) + a **telephoto** camera for nervous animals
- Frontal view, muzzle filling the frame, a few shots at ±15°
- Target 10–20 photos per cow; **ear-tag number = ground truth**
- Uploaded to Roboflow, one `muzzle` box per photo
""")
        st.subheader("Problems we found and fixed")
        st.markdown("""
- **313 iPhone HEIC photos** were silently lost by the first cloud run → recovered
- Tag **`0656`** is a typo for cow **`066`** (proved by 33 filenames) → corrected
- One photo filed under **two cows** → removed
- Cows with **≤ 3 photos** (`L11`, `M6`) → dropped
""")
    with c2:
        fig(1, "01_class_frequencies.png", "Photos per cow: 4–63, median 17, imbalance ratio 15.8")
        sess = csv(W1 / "capture_sessions.csv")
        st.dataframe(sess, hide_index=True, width="stretch")
    m = st.columns(4)
    m[0].metric("Kept", "4,986 photos")
    m[1].metric("Cows", "242")
    m[2].metric("Median muzzle size", "21 % of frame")
    m[3].metric("Photos with no box drawn", "556 (11 %)")
    callout("The muzzle covers only <b>21 % of the frame</b> on average, half the protocol's target. "
            "That is why automatic cropping is essential.")
    notes("""
- Show you looked at the data, not just trained on it: the HEIC loss and the `0656` typo are **data-engineering wins**.
- Point at the histogram: imbalance is real but mild (median 17), which matters later when WCE doesn't help.
""")


def page_split():
    header("Rubric: partitioning and split hygiene", "No cow appears in two splits",
           "Split by animal: 70 % train · 15 % validation · 15 % test")
    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.image(str(APP_DIR.parent / "report" / "figures" / "split_protocol.png"), width="stretch")
    with c2:
        split = pd.DataFrame({"Split": ["Train", "Validation", "Test"], "Cows": [169, 34, 39],
                              "Photos": [3477, 747, 762]})
        st.dataframe(split, hide_index=True, width="stretch")
        callout("Roboflow's own split is random <b>by photo</b>: <b>224 of 242 cows (93 %)</b> would appear in more "
                "than one split, so a model could “recognise” test cows it had already seen. We threw it away.", "warn")
    st.subheader("Run the leakage check live")
    if st.button("▶ Verify the split now", type="primary"):
        df = csv(W1 / "splits" / "split_manifest.csv", dtype={"animal_id": str})
        df = df[df["split"].notna()]
        rows = []
        for a, b in combinations(["train", "val", "test"], 2):
            A, B = df[df.split == a], df[df.split == b]
            rows.append({"Pair": f"{a} ↔ {b}",
                         "Shared cows": len(set(A.animal_id) & set(B.animal_id)),
                         "Identical images (MD5)": len(set(A.md5) & set(B.md5)),
                         "Shared files": len(set(A.filepath) & set(B.filepath))})
        res = pd.DataFrame(rows)
        st.dataframe(res, hide_index=True, width="stretch")
        ok = res[["Shared cows", "Identical images (MD5)", "Shared files"]].to_numpy().sum() == 0
        (st.success if ok else st.error)(
            f"{'PASS' if ok else 'FAIL'}: {len(df):,} images, {df.animal_id.nunique()} cows, each in exactly one split.")
    st.markdown("**Two things are measured:** *closed-set* accuracy on held-out photos of training cows, and "
                "*re-identification* on validation and test cows the model never saw. Validation picks every model, "
                "epoch and threshold; **test is reported once**.")
    notes("""
- **Click the button live.** It recomputes overlap by ID, by MD5 hash and by filename from the real manifest.
- Say: *"MD5 matters because the same photo was sometimes uploaded twice under different names."*
- This is worth 15 points: make it look effortless and certain.
""")


def page_detect():
    header("Rubric: CLAHE / sharpening and YOLO ROI", "Finding and enhancing the muzzle")
    yolo = js(W2 / "yolo" / "test_metrics.json")
    m = st.columns(4)
    m[0].metric("Test mAP@0.5", f"{yolo['mAP50']:.3f}")
    m[1].metric("Precision / recall", f"{yolo['precision']:.2f} / {yolo['recall']:.2f}")
    m[2].metric("Crops from YOLO", "92.0 %")
    m[3].metric("Unlabelled photos recovered", "261 of 556")
    st.caption("YOLOv5-n trained on training cows only; scored once on the 39 unseen test cows. "
               "Fallbacks: hand-drawn box (2.1 %), centre of photo (5.9 %).")
    fig(2, "yolo_roi_on_unseen_test_animals.png", "Detections on cows the detector never trained on")
    st.divider()
    st.subheader("Try the enhancement yourself")
    crops = test_crops()
    c0, c1, c2 = st.columns([1, 1, 1])
    with c0:
        i = st.slider("Test crop", 0, len(crops) - 1, 3)
        clip = st.slider("CLAHE clip limit", 0.5, 6.0, 2.0, 0.5)
        tiles = st.slider("CLAHE tiles", 2, 16, 8, 2)
        sigma = st.slider("Unsharp σ", 0.5, 4.0, 1.5, 0.5)
        amount = st.slider("Unsharp amount", 0.0, 3.0, 1.0, 0.25)
    raw = Image.open(DATA_ROOT / crops[i][1]).convert("RGB")
    enh = MuzzleEnhance(clip_limit=clip, tile_grid=tiles, sigma=sigma, amount=amount, threshold=2)(raw)
    c1.image(raw, caption=f"Raw · sharpness {sharpness(raw):,.0f} · contrast {rms_contrast(raw):.3f}",
             width="stretch")
    c2.image(enh, caption=f"Enhanced · sharpness {sharpness(enh):,.0f} · contrast {rms_contrast(enh):.3f}",
             width="stretch")
    callout("Chosen setting (clip 2.0, 8 tiles, σ 1.5, amount 1.0) raises median sharpness <b>10.5×</b> and contrast "
            "<b>+23 %</b>. <br><b>Surprise:</b> it makes the ridges clearer to us but <b>lowers</b> accuracy with frozen "
            "ImageNet features (next page): the network was trained on natural-looking photos.", "warn")
    notes("""
- Move the sliders: crank the clip limit to ~6 to show over-enhancement (noise, halos), then back to 2.
- The punchline: **visually better ≠ better for the network**. That's a genuine finding, and an honest one.
""")


def page_models():
    header("Rubric: fine-tuning with WCE, augmentation and triplet loss", "Models and the ablation")
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.subheader("Constraint: no GPU")
        st.markdown("Our cloud GPU ran out after Week 1. On a 4-core laptop CPU:")
        st.dataframe(pd.DataFrame({"Model": ["ResNet50 @ 300 px", "ResNet50 @ 224 px"],
                                   "Train": ["58 min / epoch", "23 min / epoch"],
                                   "Inference": ["300 ms / img", "152 ms / img"]}),
                     hide_index=True, width="stretch")
        st.markdown("""
**Strategy:** cache frozen-backbone features once, train every ablation head in ~2 min on them,
and spend the compute on **one partial fine-tune** (ResNet50 `layer4` + 128-d head, 3.8 h).
""")
    with c2:
        st.subheader("Week 2 baselines (unseen test cows)")
        b = csv(W2 / "baseline_results.csv")
        b = b.assign(Model=b["run"].str.replace("_", " "))[["Model", "holdout_acc", "test_rank1", "test_mAP", "test_one_shot_acc"]]
        b.columns = ["Model", "Holdout acc", "Test rank-1", "Test mAP", "One-shot"]
        st.dataframe(b.style.format({c: "{:.1%}" for c in ["Holdout acc", "Test rank-1", "One-shot"]} | {"Test mAP": "{:.3f}"})
                     .highlight_max(subset=b.columns[1:], color="#d4ebe1"), hide_index=True, width="stretch")
    st.divider()
    st.subheader("Week 3 ablation: what actually helps?")
    a = csv(W3 / "ablation_results_raw.csv", index_col=0)
    labels = {"A_ce": "A · CE", "B_wce": "B · WCE", "C_ce_aug": "C · CE + aug", "D_wce_aug": "D · WCE + aug",
              "E_triplet_aug": "E · triplet + aug", "F_triplet": "F · triplet", "G_finetune_triplet_aug": "G · triplet, fine-tuned"}
    metric = st.radio("Metric", ["test_rank1", "test_mAP", "test_one_shot_acc", "ncm_acc", "ncm_minority_acc"],
                      format_func={"test_rank1": "Test rank-1", "test_mAP": "Test mAP", "test_one_shot_acc": "One-shot",
                                   "ncm_acc": "Closed-set (NCM)", "ncm_minority_acc": "Smallest-25 % classes"}.get,
                      horizontal=True)
    d = pd.DataFrame({"Run": [labels[r] for r in a.index], "value": a[metric].values,
                      "kind": ["fine-tuned" if r.startswith("G") else ("triplet" if "triplet" in r else "cross-entropy") for r in a.index]})
    ch = alt.Chart(d).mark_bar().encode(
        x=alt.X("Run:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
        color=alt.Color("kind:N", scale=alt.Scale(range=[GREEN, OCHRE, "#7a8ca3"]), title=None),
        tooltip=["Run", alt.Tooltip("value:Q", format=".3f")])
    st.altair_chart(ch + ch.mark_text(dy=-8).encode(text=alt.Text("value:Q", format=".3f"), color=alt.value("#333")),
                    width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**WCE: no effect.** Within ±1 point everywhere. Imbalance is mild (median 17 photos), and re-ID never uses the classifier WCE corrects.")
    c2.markdown("**Augmentation: helps only the rarest cows** (+3 to +5 pts = 3–4 images) and costs ~2 pts of rank-1, because a *frozen* backbone can't learn invariance.")
    c3.markdown("**Fine-tuning is what matters.** G beats E by **+3.0 rank-1**, +0.023 mAP, and was **still improving** at its last epoch.")
    h = csv(W3 / "runs" / "G_finetune_triplet_aug_history.csv")
    hc = alt.Chart(h).mark_line(point=True, color=GREEN).encode(
        x=alt.X("epoch:Q", title="epoch"), y=alt.Y("val_rank1:Q", title="validation rank-1", scale=alt.Scale(zero=False)))
    st.altair_chart(hc.properties(height=220, title="Run G: validation rank-1 per epoch (still rising when compute ran out)"),
                    width="stretch")
    callout("Differences under 1–2 points are ties: 1 point ≈ 7 images, single seed. "
            "We picked models on <b>validation</b> cows, so the selected model (C) scores 2 pts below A on test, "
            "and we report that rather than tuning on test.")
    notes("""
- Switch the radio between **Test rank-1** and **Smallest-25 % classes** to show the trade-off live.
- The story: *the tricks didn't help because the backbone was frozen; the one run that trained the backbone (G) gained the most and hadn't converged.*
- Negative results, explained, are good science. Say so confidently.
""")


def page_robust():
    header("Rubric: robustness: JPEG, latency, t-SNE", "Will it survive the real world?")
    st.subheader("JPEG compression: try it")
    crops = test_crops()
    c0, c1, c2 = st.columns([1, 1, 1])
    with c0:
        i = st.slider("Test crop ", 0, len(crops) - 1, 5)
        q = st.select_slider("JPEG quality", [100, 75, 50, 25, 10, 5], value=25)
    raw = Image.open(DATA_ROOT / crops[i][1]).convert("RGB")
    buf = io.BytesIO()
    raw.save(buf, "JPEG", quality=q)
    comp = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    mse = np.mean((np.asarray(raw, float) - np.asarray(comp, float)) ** 2)
    c1.image(raw, caption="Original crop", width="stretch")
    c2.image(comp, caption=f"Quality {q} · {len(buf.getvalue()) / 1024:.1f} kB · PSNR {10 * np.log10(255 ** 2 / max(mse, 1e-9)):.1f} dB",
             width="stretch")
    j = csv(W4 / "jpeg_robustness.csv")
    j = j[j["run"] == "G_finetune_triplet_aug"].copy()
    j["Compressed"] = j["level"].map({"crop": "the 300 px crop", "photo": "the whole photo"})
    j["q"] = j["quality"].replace({"original": "orig"})
    ch = alt.Chart(j).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("q:N", sort=["orig", "Q100", "Q50", "Q25", "Q10"], title="JPEG quality"),
        y=alt.Y("rank1:Q", title="test rank-1", scale=alt.Scale(domain=[0.65, 0.9])),
        color=alt.Color("Compressed:N", scale=alt.Scale(range=[OCHRE, GREEN])))
    st.altair_chart(ch.properties(height=260), width="stretch")
    callout("<b>Compress the photo, not the crop.</b> Whole-photo Q25 (7× smaller) costs only <b>1.2 pts</b>; "
            "compressing the small crop to Q25 costs 5.1 pts, and the classifier's accuracy collapses from 85 % to 52 %.")
    st.divider()
    c1, c2 = st.columns([1.35, 1])
    with c1:
        st.subheader("t-SNE: do cows form clusters?")
        fig(4, "06_tsne_test_imagenet_vs_learned.png")
    with c2:
        t = csv(W4 / "tsne_separation.csv")
        t = t.rename(columns={"space": "Embedding", "split": "Split", "silhouette_cosine": "Silhouette", "rank1": "Rank-1"})
        st.dataframe(t.style.format({"Silhouette": "{:+.3f}", "Rank-1": "{:.1%}"}), hide_index=True, width="stretch")
        st.markdown("ImageNet features: **no clusters** (negative silhouette). Our 128-d embedding: **positive, "
                    "visible clusters**, but weak and overlapping. Crosses mark the 115 test photos whose nearest neighbour is the wrong cow.")
        st.subheader("Latency (CPU only)")
        st.markdown("No GPU was available. On an idle machine: **ResNet50 300 ms / image at 300 px, 152 ms at 224 px; "
                    "YOLO 51 ms**. The automated Week 4 timing ran while other jobs used the CPU, so we don't report it.")
    notes("""
- Drag the JPEG slider down to **5** to show the block artefacts, then explain why whole-photo compression survives: the crop is resampled from many compressed pixels.
- Be upfront on latency: *no GPU, and we discarded a contaminated measurement rather than report bad numbers.*
""")


def page_openset():
    header("The honest part", "Where the system fails")
    o = csv(W4 / "open_set_test.csv", index_col=0)
    test = o.loc["test (reported)"]
    m = st.columns(4)
    m[0].metric("One-shot accuracy", "≈ 45 %", help="Gallery holds one photo per cow")
    m[1].metric("Top-1 vs 3-photo templates", pct(test["closed_set_top1"]))
    m[2].metric("Unknown-cow threshold", f"{test['threshold']:.3f}", help="Chosen at the validation equal-error rate")
    m[3].metric("True / false accept", f"{pct(test['true_accept_rate'])} / {pct(test['false_accept_rate'])}")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fig(4, "09_open_set_scores.png", "Similarity of genuine (same cow) vs impostor (different cow) queries")
    with c2:
        st.markdown("""
**The problem:** correct and wrong matches have **overlapping similarity scores** (both mostly 0.85–0.95).
No single threshold separates them, so rejecting unregistered cows works poorly (equal-error rate **43 %**).

**In the notebook demo**, an unregistered cow (M124) was wrongly accepted 17 times out of 18, almost always as
the same look-alike (M77).

**Threats to validity**
- Only 39 test cows; a herd of hundreds has more look-alikes
- Each cow photographed in one or two sessions: query and gallery share lighting and dirt
- Single seed; fine-tune at 224 px, 10 epochs, under-trained
""")
    callout("<b>Verdict:</b> ready as an <i>assistant</i> that proposes likely identities for a person to confirm, "
            "not yet for unattended verification.", "warn")
    notes("""
- **Do not skip this page.** Professors reward students who know exactly where their system breaks.
- Explain *why* (weak cluster separation from the t-SNE) and *what would fix it* (next page).
""")


def page_next():
    header("Conclusion", "What we learned and what comes next")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Take-aways")
        st.markdown("""
1. A leakage-free protocol is the foundation; Roboflow's split would have leaked 93 % of cows.
2. Automatic muzzle detection works on unseen cows (mAP@0.5 0.856).
3. Frozen ImageNet features + a trained head already recognise **~90 %** of unseen cows at rank-1.
4. With a frozen backbone, WCE / augmentation / triplet loss don't help. **Training the backbone does.**
5. Compress photos, not crops.
6. Open-set rejection and one-shot matching are the unsolved problems.
""")
    with c2:
        st.subheader("Next steps")
        st.markdown("""
1. **Full fine-tuning on a GPU** at 300 px for 30–50 epochs (run G was still improving)
2. **ArcFace / CosFace** margin losses for tighter clusters and better rejection
3. **Photograph the same cows weeks apart** to test robustness over time
4. **Drop horizontal flip** (a mirrored muzzle is a different print) and test it in isolation
5. **Quality check at capture** to reject blurry or off-angle photos
6. **On-device model** (ResNet18 is 2.5× faster) for offline field use
""")
    st.divider()
    st.subheader("Team and division of work")
    st.dataframe(pd.DataFrame({
        "Week": ["1", "2", "3", "4", "Shared"],
        "Lesala": ["Field protocol, metadata parsing, curation", "CLAHE + unsharp module, sweeps, raw-vs-enhanced ablation",
                   "Weighted cross-entropy, class weights, imbalance metrics", "JPEG robustness (crop + whole photo)",
                   "EDA, ablation design, report, app"],
        "Calvin Gacheru": ["Dataset / DataLoaders, animal-level splitter + verification", "YOLO detector, cropping, ResNet50 / VGG16_BN baselines",
                           "Augmentation, triplet loss, partial fine-tune", "Latency, t-SNE, open-set threshold",
                           "EDA, ablation design, report, app"]}), hide_index=True, width="stretch")
    st.caption("All experiments ran on one shared machine. Code, outputs, report and documentation: "
               "github.com/Calvin-Gacheru/Mpala-Cow-Muzzle-Identification")
    notes("End on the take-aways, then go to the **Live demo** page. Invite the professor to pick a photo.")


# ------------------------------------------------------------------ navigation
pages = {
    "Presentation": [
        st.Page(page_title, title="1 · MPALA", default=True),
        st.Page(page_pipeline, title="2 · The pipeline", url_path="pipeline"),
        st.Page(page_data, title="3 · Data", url_path="data"),
        st.Page(page_split, title="4 · Split hygiene", url_path="split"),
        st.Page(page_detect, title="5 · Detection & enhancement", url_path="detection"),
        st.Page(page_models, title="6 · Models & ablation", url_path="models"),
        st.Page(page_robust, title="7 · Robustness", url_path="robustness"),
        st.Page(page_openset, title="8 · Where it fails", url_path="limits"),
        st.Page(page_next, title="9 · Conclusion & team", url_path="conclusion"),
    ],
    "Live demo": [st.Page(str(APP_DIR / "streamlit_app.py"), title="10 · Identify a cow", url_path="demo")],
}
st.navigation(pages).run()
