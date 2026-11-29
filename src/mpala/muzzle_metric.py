"""Triplet Loss (FaceNet), training on cached backbone features, one partial fine-tune, and the shared evaluation.

CPU plan (Week 3):
  * Runs A–F train a head on cached features of the frozen ImageNet ResNet50. Heavy augmentation is applied
    offline: features are extracted from V augmented copies of every fit image, and each epoch every image
    uses one randomly chosen copy (V = 1 with the clean features means no augmentation).
  * Run G fine-tunes the last ResNet block (layer4) and a FaceNet head end to end on images, with
    augmentation applied online.
Every checkpoint follows the format that mpala.muzzle_infer.load_model reads in Week 4.
"""
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler

from mpala.muzzle_imbalance import imbalance_metrics, per_class_report
from mpala.muzzle_train import _head_optimizer, head_embed, head_scores, make_scheduler, reid_metrics


# ── Triplet losses ─────────────────────────────────────────────────────────────────────────────────

def pairwise_distances(emb: torch.Tensor) -> torch.Tensor:
    """Euclidean distances between L2-normalised embeddings: ||a-b||² = 2 - 2·a·b."""
    d2 = (2.0 - 2.0 * emb @ emb.T).clamp_min(0.0)
    return torch.sqrt(d2 + 1e-12)


def batch_hard_triplet_loss(emb, labels, margin=0.2):
    """For each anchor: hardest positive (farthest same animal) and hardest negative (closest other animal).
    Returns (mean loss, fraction of anchors still violating the margin)."""
    D = pairwise_distances(emb)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos, neg = same & ~eye, ~same
    d_ap = (D * pos).max(1).values
    d_an = D.masked_fill(~neg, float("inf")).min(1).values
    valid = pos.any(1) & neg.any(1)
    losses = F.relu(d_ap - d_an + margin)[valid]
    return losses.mean(), float((losses > 0).float().mean()) if len(losses) else 0.0


def semi_hard_triplet_loss(emb, labels, margin=0.2):
    """FaceNet mining: for every (anchor, positive) pair, the closest negative that is still FARTHER than the
    positive (d_ap < d_an); if none exists, the hardest negative."""
    D = pairwise_distances(emb)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos, neg = same & ~eye, ~same
    ap, an = D.unsqueeze(2), D.unsqueeze(1)                 # [a, p, 1], [a, 1, n]
    semi = neg.unsqueeze(1) & (an > ap)
    d_semi = an.masked_fill(~semi, float("inf")).min(2).values
    d_hard = D.masked_fill(~neg, float("inf")).min(1).values[:, None].expand_as(d_semi)
    d_neg = torch.where(torch.isinf(d_semi), d_hard, d_semi)
    losses = F.relu(D - d_neg + margin)[pos & neg.any(1, keepdim=True)]
    return losses.mean(), float((losses > 0).float().mean()) if len(losses) else 0.0


LOSSES = {"batch_hard": batch_hard_triplet_loss, "semi_hard": semi_hard_triplet_loss}


class PKSampler(Sampler):
    """Batches of P animals × K images each, so every anchor has positives and negatives in its batch.
    Animals with fewer than K images are sampled with replacement."""

    def __init__(self, labels, p=16, k=4, n_batches=None, seed=0):
        self.by_class = defaultdict(list)
        for i, y in enumerate(labels):
            self.by_class[int(y)].append(i)
        self.classes = sorted(self.by_class)
        self.p, self.k, self.seed, self.epoch = min(p, len(self.classes)), k, seed, 0
        self.n_batches = n_batches or max(1, len(labels) // (self.p * self.k))

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.n_batches):
            batch = []
            for c in rng.choice(self.classes, self.p, replace=False):
                idx = self.by_class[c]
                batch.extend(rng.choice(idx, self.k, replace=len(idx) < self.k).tolist())
            yield batch

    def __len__(self):
        return self.n_batches


# ── Heads on cached features (runs A–F) ────────────────────────────────────────────────────────────

def fit_feature_head(head, fit_views, y_fit, holdout, val, cfg, out_dir, criterion=None, seed=42, log=print):
    """Train a FeatureHead (cfg["loss"] = "ce"/"wce") or EmbeddingHead ("triplet") on cached features.

    fit_views: (V, N, D) float32 — V feature copies of the N fit images; each epoch every image uses one random copy.
    holdout:   (X, y), classifiers only; val: (X, animal_ids) of the val animals.
    Best epoch = highest val re-ID rank-1, ties -> lower training loss. Writes best.pt (muzzle_infer format),
    history.csv and config.json to out_dir. Returns (head with the best weights, history DataFrame).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    triplet = cfg["loss"] == "triplet"
    views, y = torch.as_tensor(fit_views), torch.as_tensor(y_fit)
    V, N, D = views.shape
    opt = _head_optimizer(head, cfg["optimizer"], cfg["lr"], cfg.get("weight_decay", 1e-4))
    sched = make_scheduler(opt, cfg["scheduler"], cfg["epochs"], warmup=cfg.get("warmup", 3))
    sampler = PKSampler(y_fit, cfg.get("P", 16), cfg.get("K", 4), seed=seed) if triplet else None
    loss_fn = LOSSES[cfg.get("mining", "batch_hard")]
    criterion = criterion or nn.CrossEntropyLoss()
    bs = cfg.get("batch_size", 64)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    history, best_key, best_state = [], None, None
    for epoch in range(cfg["epochs"]):
        t0 = time.time()
        X = views[torch.as_tensor(rng.integers(V, size=N)), torch.arange(N)]
        head.train()
        batches = list(sampler) if triplet else torch.randperm(N, generator=torch.Generator().manual_seed(seed + epoch)).split(bs)
        tot, act, nb = 0.0, 0.0, 0
        for idx in batches:
            idx = torch.as_tensor(idx)
            if len(idx) < 2:                                   # BatchNorm needs two samples
                continue
            out = head(X[idx])
            if triplet:
                loss, frac = loss_fn(out, y[idx], cfg.get("margin", 0.2))
                act += frac
            else:
                loss = criterion(out, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        row = {"epoch": epoch + 1, "train_loss": tot / nb}
        if triplet:
            row["active_triplets"] = act / nb
        else:
            row["holdout_loss"], row["holdout_acc"], row["holdout_top5"] = head_scores(head, *holdout, nn.CrossEntropyLoss())
        reid = reid_metrics(head_embed(head, val[0]), val[1], one_shot_trials=3)
        row.update(val_rank1=reid["rank1"], val_mAP=reid["mAP"], lr=opt.param_groups[0]["lr"],
                   seconds=round(time.time() - t0, 2))
        sched.step(row.get("holdout_loss", row["train_loss"])) if cfg["scheduler"] == "plateau" else sched.step()
        history.append(row)
        key = (row["val_rank1"], -row["train_loss"])
        if best_key is None or key > best_key:
            best_key = key
            best_state = {"model": {k: v.clone() for k, v in head.state_dict().items()}, "epoch": epoch + 1}
        if (epoch + 1) % 10 == 0 or epoch == 0:
            extra = f"active {row['active_triplets']:.2f}" if triplet else f"holdout acc {row['holdout_acc']:.3f}"
            log(f"ep {epoch + 1:3d}/{cfg['epochs']} | loss {row['train_loss']:.4f} | {extra} | "
                f"val rank1 {row['val_rank1']:.3f} mAP {row['val_mAP']:.3f} | lr {row['lr']:.1e}")
    hist = pd.DataFrame(history)
    hist.to_csv(out_dir / "history.csv", index=False)
    size_key = "embed_dim" if triplet else "n_classes"
    size = head.proj[-1].out_features if triplet else head.out.out_features
    torch.save({**best_state, "cfg": cfg, "feat_dim": int(D), size_key: int(size)}, out_dir / "best.pt")
    head.load_state_dict(best_state["model"])
    log(f"best epoch {best_state['epoch']} (val rank-1 {best_key[0]:.3f})")
    return head, hist


# ── Partial fine-tune on images (run G) ────────────────────────────────────────────────────────────

def set_trainable(model, train_layers):
    """Freeze the backbone except the named children (e.g. ("layer4",)); the head always trains."""
    for name, child in model.backbone.named_children():
        for p in child.parameters():
            p.requires_grad = name in train_layers
    for p in model.head.parameters():
        p.requires_grad = True


def train_mode(model, train_layers):
    """Frozen backbone blocks stay in eval mode so their BatchNorm statistics do not drift."""
    model.train()
    for name, child in model.backbone.named_children():
        if name not in train_layers:
            child.eval()


@torch.inference_mode()
def embed_loader(model, loader, device="cpu", log=None):
    model.eval()
    out, t0, n = [], time.time(), 0
    for i, b in enumerate(loader):
        x = b[0].to(device).contiguous(memory_format=torch.channels_last)
        out.append(model.embed(x).float().cpu())
        n += len(x)
        if log and i % 20 == 0:
            log(f"    {n}/{len(loader.dataset)} | {time.time() - t0:.0f}s")
    return torch.cat(out).numpy()


def fit_partial_finetune(model, loaders, val_ids, cfg, ckpt_dir, device="cpu", log=print):
    """Triplet fine-tuning of the backbone blocks in cfg["train_layers"] plus the head of a MuzzleModel.

    loaders: "fit" (PK batch sampler, augmented) and "val" (clean). Epoch 0 = the starting model, before any update.
    Saves last.pt after every epoch (an interrupted run resumes) and best.pt (highest val rank-1, muzzle_infer format).
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    layers = tuple(cfg["train_layers"])
    set_trainable(model, layers)
    bb = [p for p in model.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb, "lr": cfg["lr"] * cfg.get("backbone_lr_mult", 0.1)},
                             {"params": model.head.parameters(), "lr": cfg["lr"]}], weight_decay=cfg.get("weight_decay", 1e-4))
    sched = make_scheduler(opt, "cosine", cfg["epochs"], warmup=cfg.get("warmup", 1))
    loss_fn = LOSSES[cfg.get("mining", "batch_hard")]
    last = ckpt_dir / "last.pt"
    if last.exists():
        s = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        history, best_key = s["history"], tuple(s["best_key"])
        loaders["fit"].batch_sampler.epoch = len(history) - 1
        log(f"Resumed after epoch {len(history) - 1}/{cfg['epochs']}")
    else:
        r = reid_metrics(embed_loader(model, loaders["val"], device), val_ids, one_shot_trials=3)
        history = [{"epoch": 0, "train_loss": np.nan, "active_triplets": np.nan, "val_rank1": r["rank1"],
                    "val_mAP": r["mAP"], "lr": 0.0, "seconds": 0.0}]
        best_key = (r["rank1"], -np.inf)                      # (val rank-1, -training loss)
        torch.save(_finetune_ckpt(model, cfg, 0), ckpt_dir / "best.pt")
        log(f"ep   0 (start) | val rank1 {r['rank1']:.3f} mAP {r['mAP']:.3f}")
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))

    for epoch in range(len(history), cfg["epochs"] + 1):
        t0 = time.time()
        train_mode(model, layers)
        tot, act, nb = 0.0, 0.0, 0
        for i, (x, y) in enumerate(loaders["fit"]):
            x = x.to(device).contiguous(memory_format=torch.channels_last)
            loss, frac = loss_fn(model.embed(x), y.to(device), cfg.get("margin", 0.2))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, act, nb = tot + loss.item(), act + frac, nb + 1
            if i % 10 == 0:
                log(f"    batch {i + 1}/{len(loaders['fit'])} | loss {tot / nb:.4f} | {time.time() - t0:.0f}s")
        lr_now = opt.param_groups[1]["lr"]
        sched.step()
        r = reid_metrics(embed_loader(model, loaders["val"], device), val_ids, one_shot_trials=3)
        row = {"epoch": epoch, "train_loss": tot / nb, "active_triplets": act / nb, "val_rank1": r["rank1"],
               "val_mAP": r["mAP"], "lr": lr_now, "seconds": round(time.time() - t0, 1)}
        history.append(row)
        if (r["rank1"], -row["train_loss"]) > best_key:
            best_key = (r["rank1"], -row["train_loss"])
            torch.save(_finetune_ckpt(model, cfg, epoch), ckpt_dir / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "history": history, "best_key": list(best_key)}, ckpt_dir / "last.pt.tmp")
        (ckpt_dir / "last.pt.tmp").replace(last)
        pd.DataFrame(history).to_csv(ckpt_dir / "history.csv", index=False)
        log(f"ep {epoch:3d}/{cfg['epochs']} | triplet loss {row['train_loss']:.4f} | active {row['active_triplets']:.2f} "
            f"| val rank1 {r['rank1']:.3f} mAP {r['mAP']:.3f} | {row['seconds'] / 60:.1f} min")
    best = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    return model, pd.DataFrame(history)


def _finetune_ckpt(model, cfg, epoch):
    return {"model": {k: v.detach().clone() for k, v in model.state_dict().items()}, "epoch": epoch, "cfg": cfg,
            "feat_dim": int(model.head.proj[0].in_features), "embed_dim": int(model.head.proj[-1].out_features)}


# ── Shared evaluation ──────────────────────────────────────────────────────────────────────────────

def nearest_centroid(emb_ref, y_ref, emb_query):
    """Classify queries by cosine similarity to each class's mean (re-normalised) reference embedding."""
    classes = np.unique(y_ref)
    cent = np.stack([emb_ref[y_ref == c].mean(0) for c in classes])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    return classes[np.argmax(emb_query @ cent.T, axis=1)]


def full_evaluation(emb: dict, y_fit, y_hold, val_ids, test_ids, train_counts, logits_hold=None):
    """The same metrics for every model, from embeddings of the fit, holdout, val and test images.

    closed set (train animals, holdout images): softmax head (classifiers) and nearest class centroid (all models)
        -> accuracy, balanced accuracy, accuracy on the smallest 25 % of classes
    re-ID (unseen val / test animals): rank-1, rank-5, mAP, one-shot accuracy
    """
    out, reports = {}, {}
    p_ncm = nearest_centroid(emb["fit"], np.asarray(y_fit), emb["holdout"])
    out.update({f"ncm_{k}": v for k, v in imbalance_metrics(y_hold, p_ncm, train_counts).items()})
    reports["ncm"] = per_class_report(y_hold, p_ncm, train_counts)
    if logits_hold is not None:
        p = np.asarray(logits_hold).argmax(1)
        out.update({f"softmax_{k}": v for k, v in imbalance_metrics(y_hold, p, train_counts).items()})
        reports["softmax"] = per_class_report(y_hold, p, train_counts)
    for split, ids in (("val", val_ids), ("test", test_ids)):
        r = reid_metrics(emb[split], ids)
        out.update({f"{split}_{k}": r[k] for k in ("rank1", "rank5", "mAP", "one_shot_acc")})
    return out, reports
