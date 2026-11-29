"""Week 4: load the selected models, JPEG degradation, latency timing, and the register / identify demo.

Checkpoint contract (written by Week 3, read here)
--------------------------------------------------
`outputs/week3/selected_models.json` names two models, `best_overall` and `embedding_128d`. Each entry has:
    run         run name
    checkpoint  path to a torch file (absolute, or relative to DATA_ROOT)
    kind        "head": a head trained on cached features of the frozen ImageNet backbone
                "full": a fine-tuned network, saved as the state dict of a MuzzleModel(backbone, head)
    arch        backbone name, e.g. "resnet50"
    img_size    input side in pixels (300 for the cached-feature heads, 224 for the partial fine-tune)
    enhance     whether CLAHE + unsharp masking is applied to the crop
The torch file holds {"model": state_dict, "feat_dim": int, "cfg": {...}} plus either
    "n_classes": int  -> FeatureHead (softmax classifier; its embedding is the 512-d hidden layer), or
    "embed_dim": int  -> EmbeddingHead (FaceNet / triplet; the L2-normalised embed_dim-d output).
"""
import io
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from mpala.muzzle_roi import center_box, crop_square
from mpala.muzzle_train import FeatureHead, backbone_only


class EmbeddingHead(nn.Module):
    """FaceNet projection head: Linear -> BatchNorm -> ReLU -> Linear(dim), L2-normalised. No classifier."""

    def __init__(self, feat_dim, dim=128, hidden=512):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(feat_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
                                  nn.Linear(hidden, dim))

    def forward(self, x):
        return F.normalize(self.proj(x), dim=1)

    def embed(self, x):
        return self.forward(x)


class MuzzleModel(nn.Module):
    """Backbone + head. forward(x) -> (L2-normalised embedding, logits or None)."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    @property
    def is_classifier(self):
        return isinstance(self.head, FeatureHead)

    def forward_features(self, f):
        return self.head.embed(f), (self.head(f) if self.is_classifier else None)

    def forward(self, x):
        return self.forward_features(self.backbone(x))

    def embed(self, x):
        return self.head.embed(self.backbone(x))


def build_head(ck: dict) -> nn.Module:
    cfg = ck.get("cfg", {})
    hidden = cfg.get("hidden", 512)
    if "embed_dim" in ck:
        return EmbeddingHead(ck["feat_dim"], ck["embed_dim"], hidden)
    return FeatureHead(ck["feat_dim"], ck["n_classes"], hidden, cfg.get("dropout", 0.3))


def load_model(spec: dict, device="cpu", backbone=None):
    """Build the model named by a selected_models.json entry. Returns (model in eval mode, load seconds).

    The load time covers reading the checkpoint, building the backbone (including reading its ImageNet weights
    from the torchvision cache) and moving it to `device`. A frozen backbone can be shared between "head" models
    by passing it in; it is then not counted in the load time.
    """
    t0 = time.perf_counter()
    ck = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)
    head = build_head(ck)
    if spec["kind"] == "head":
        head.load_state_dict(ck["model"])
        model = MuzzleModel(backbone if backbone is not None else backbone_only(spec["arch"], pretrained=True), head)
    elif spec["kind"] == "full":
        model = MuzzleModel(backbone_only(spec["arch"], pretrained=False), head)
        model.load_state_dict(ck["model"])
    else:
        raise ValueError(f"unknown model kind {spec['kind']!r}")
    model = model.eval().to(device).to(memory_format=torch.channels_last)
    if device == "cuda":
        torch.cuda.synchronize()
    return model, time.perf_counter() - t0


# ── JPEG degradation ───────────────────────────────────────────────────────────────────────────────

def jpeg_roundtrip(img: Image.Image, quality):
    """Encode with Pillow's baseline JPEG encoder at `quality` and decode again. Returns (image, encoded bytes).

    Pillow (libjpeg) splits the image into 8x8 blocks, takes the DCT of each block, and divides the coefficients
    by quantisation tables scaled by `quality`; lower quality discards more high-frequency detail. Chroma is
    subsampled 4:2:0 at every quality (Pillow's default). quality=None returns the image unchanged.
    """
    if quality is None:
        return img, -1
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    n = buf.tell()
    buf.seek(0)
    return Image.open(buf).convert("RGB"), n


def psnr(a: Image.Image, b: Image.Image) -> float:
    x = np.asarray(a, dtype=np.float32)
    y = np.asarray(b, dtype=np.float32)
    mse = float(((x - y) ** 2).mean())
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


class JpegCrops(Dataset):
    """300x300 crops re-encoded at a JPEG quality, then transformed. Items: (tensor, encoded bytes, PSNR dB)."""

    def __init__(self, paths, quality, transform):
        self.paths, self.quality, self.transform = list(paths), quality, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        out, n = jpeg_roundtrip(img, self.quality)
        return self.transform(out), n, (psnr(img, out) if self.quality is not None else float("inf"))


@torch.inference_mode()
def run_models(models: dict, loader, device="cpu", log=print, log_every=20):
    """Run several models over one loader. Models that share a backbone object run it only once per batch.

    Returns {name: {"emb": (N, d), "logits": (N, C) or None}} and a dict of per-image extras from the loader.
    """
    out = {n: {"emb": [], "logits": []} for n in models}
    extras = {"bytes": [], "psnr": []}
    t0, done, total = time.time(), 0, len(loader.dataset)
    for i, (x, n_bytes, db) in enumerate(loader):
        x = x.to(device).contiguous(memory_format=torch.channels_last)
        feats = {}
        for name, m in models.items():
            key = id(m.backbone)
            if key not in feats:
                feats[key] = m.backbone(x)
            e, lg = m.forward_features(feats[key])
            out[name]["emb"].append(e.float().cpu())
            if lg is not None:
                out[name]["logits"].append(lg.float().cpu())
        extras["bytes"].append(n_bytes)
        extras["psnr"].append(db)
        done += len(x)
        if log and (i % log_every == 0 or done == total):
            el = time.time() - t0
            log(f"  {done:5d}/{total} | {el:5.0f}s | ~{el / done * (total - done) / 60:.1f} min left")
    res = {n: {"emb": torch.cat(v["emb"]).numpy(),
               "logits": torch.cat(v["logits"]).numpy() if v["logits"] else None} for n, v in out.items()}
    return res, {k: torch.cat(v).numpy() for k, v in extras.items()}


# ── Re-identification across qualities and open-set enrolment ─────────────────────────────────────

def cross_reid(emb_q: np.ndarray, emb_g: np.ndarray, ids, one_shot_trials: int = 10, seed: int = 0) -> dict:
    """Queries at one JPEG quality searched against a gallery of the same images at another quality.

    Row i of emb_q and emb_g is the same photo; image i is never matched with itself. With emb_q == emb_g this
    equals muzzle_train.reid_metrics. One-shot: one gallery image per animal, every other image is a query.
    """
    ids = np.asarray(ids)
    sim = emb_q @ emb_g.T
    np.fill_diagonal(sim, -np.inf)
    order = np.argsort(-sim, axis=1)[:, :-1]
    match = ids[order] == ids[:, None]
    has_pos = match.any(1)
    prec = np.cumsum(match, 1) / np.arange(1, match.shape[1] + 1)
    ap = (prec * match).sum(1)[has_pos] / match.sum(1)[has_pos]
    rng = np.random.default_rng(seed)
    uniq = np.unique(ids)
    accs = []
    for _ in range(one_shot_trials):
        gallery = np.array([rng.choice(np.where(ids == a)[0]) for a in uniq])
        q = np.setdiff1d(np.arange(len(ids)), gallery)
        accs.append((uniq[np.argmax(emb_q[q] @ emb_g[gallery].T, axis=1)] == ids[q]).mean())
    return {"rank1": float(match[:, 0][has_pos].mean()), "rank5": float(match[:, :5].any(1)[has_pos].mean()),
            "mAP": float(ap.mean()), "one_shot_acc": float(np.mean(accs))}


def templates(emb: np.ndarray, ids):
    """One L2-normalised mean embedding per animal. Returns (animal ids, (A, d) templates)."""
    ids = np.asarray(ids)
    uniq = np.unique(ids)
    t = np.stack([emb[ids == a].mean(0) for a in uniq])
    return uniq, t / np.linalg.norm(t, axis=1, keepdims=True)


def enrolment_scores(emb: np.ndarray, ids, n_enroll: int = 3, trials: int = 5, seed: int = 0) -> dict:
    """Register every animal from `n_enroll` images, query with the rest.

    For each query: `genuine` = similarity to its own animal's template, `impostor` = best similarity to any other
    animal's template (what an unregistered cow would score), `correct` = its own template ranks first.
    Animals with fewer than n_enroll + 1 images are skipped.
    """
    ids = np.asarray(ids)
    rng = np.random.default_rng(seed)
    gen, imp, cor = [], [], []
    for _ in range(trials):
        enrol = np.zeros(len(ids), bool)
        for a in np.unique(ids):
            idx = np.where(ids == a)[0]
            if len(idx) > n_enroll:
                enrol[rng.choice(idx, n_enroll, replace=False)] = True
        uniq, T = templates(emb[enrol], ids[enrol])
        q = np.where(~enrol & np.isin(ids, uniq))[0]
        s = emb[q] @ T.T
        own = ids[q][:, None] == uniq[None, :]
        gen.append(s[own])
        imp.append(np.where(own, -np.inf, s).max(1))
        cor.append(uniq[s.argmax(1)] == ids[q])
    return {"genuine": np.concatenate(gen), "impostor": np.concatenate(imp), "correct": np.concatenate(cor)}


def eer_threshold(genuine: np.ndarray, impostor: np.ndarray):
    """Threshold where the false-reject rate of genuine scores equals the false-accept rate of impostors."""
    cand = np.unique(np.concatenate([genuine, impostor]))
    frr = np.searchsorted(np.sort(genuine), cand, side="left") / len(genuine)
    far = 1 - np.searchsorted(np.sort(impostor), cand, side="left") / len(impostor)
    i = int(np.argmin(np.abs(frr - far)))
    return float(cand[i]), float((frr[i] + far[i]) / 2)


def open_set_rates(scores: dict, threshold: float) -> dict:
    """Decision rule: accept the top match if its similarity >= threshold, otherwise answer 'unknown cow'."""
    g, i, c = scores["genuine"], scores["impostor"], scores["correct"]
    return {"closed_set_top1": float(c.mean()),
            "true_accept_rate": float((c & (g >= threshold)).mean()),     # right animal and accepted
            "false_accept_rate": float((i >= threshold).mean())}          # unregistered cow accepted as someone


# ── Timing ─────────────────────────────────────────────────────────────────────────────────────────

def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def time_ms(fn, device="cpu", warmup=10, iters=50) -> np.ndarray:
    """Wall time of fn() in ms per call, after `warmup` untimed calls; CUDA work is synchronised before and after."""
    for _ in range(warmup):
        fn()
    sync(device)
    out = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync(device)
        out.append((time.perf_counter() - t0) * 1000)
    return np.array(out)


# ── End-to-end identification ──────────────────────────────────────────────────────────────────────

class MuzzleIdentifier:
    """Raw photo -> YOLO muzzle box -> square crop -> CLAHE + unsharp -> embedding -> nearest registered animal.

    register(animal_id, images) stores the embeddings of a few photos; identify(image) compares a new photo with
    each animal's mean embedding (cosine similarity) and answers "unknown" below `threshold`.
    """

    def __init__(self, cropper, model, transform, device="cpu", threshold=None):
        self.cropper, self.model, self.transform, self.device = cropper, model, transform, device
        self.threshold = threshold
        self.gallery, self.gallery_crops = {}, {}

    @torch.inference_mode()
    def embed_images(self, images):
        """List of PIL photos -> (embeddings (N, d), crops, boxes, confidences). A missed muzzle uses the centre 60 %."""
        crops, boxes, confs = [], [], []
        for img, (box, conf) in zip(images, self.cropper.detect(images)):
            if box is None:
                box = center_box(*img.size)
            crops.append(crop_square(img, box, self.cropper.size, self.cropper.pad))
            boxes.append(box)
            confs.append(conf)
        x = torch.stack([self.transform(c) for c in crops]).to(self.device).contiguous(memory_format=torch.channels_last)
        return self.model.embed(x).float().cpu().numpy(), crops, boxes, confs

    def register(self, animal_id, images):
        emb, crops, _, confs = self.embed_images(images)
        self.gallery[str(animal_id)] = emb
        self.gallery_crops[str(animal_id)] = crops
        return confs

    def unregister(self, animal_id):
        self.gallery.pop(str(animal_id), None)
        self.gallery_crops.pop(str(animal_id), None)

    def identify(self, image, top_k=3) -> dict:
        assert self.gallery, "register at least one animal first"
        emb, crops, boxes, confs = self.embed_images([image])
        ids = list(self.gallery)
        T = np.stack([self.gallery[a].mean(0) for a in ids])
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        sims = T @ emb[0]
        order = np.argsort(-sims)[:top_k]
        best = float(sims[order[0]])
        accepted = self.threshold is None or best >= self.threshold
        return {"animal_id": ids[order[0]] if accepted else "unknown", "similarity": best, "accepted": accepted,
                "top_k": [(ids[j], float(sims[j])) for j in order], "crop": crops[0], "box": boxes[0],
                "conf": confs[0]}


def resolve(path, root) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(root) / p
