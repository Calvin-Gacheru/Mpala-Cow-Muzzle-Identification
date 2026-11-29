"""Backbones, training loop with checkpoint/resume, and re-identification metrics for MPALA."""
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

RESNETS = {"resnet18", "resnet34", "resnet50", "resnet101", "wide_resnet50_2"}


class MuzzleNet(nn.Module):
    """ImageNet backbone + custom fully-connected classification head.

    embed(x) returns the L2-normalised backbone features (2048-d for ResNet50, 512-d for VGG16_BN),
    used for re-identification of animals that were not in the training set.
    """

    def __init__(self, arch="resnet50", n_classes=10, pretrained=True, hidden=512, dropout=0.3):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        if arch in RESNETS:
            backbone = getattr(models, arch)(weights=weights)
            feat_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif arch.startswith("vgg"):
            backbone = getattr(models, arch)(weights=weights)
            backbone.avgpool = nn.AdaptiveAvgPool2d(1)     # 512×1×1 instead of the 25088-d 7×7 flatten
            backbone.classifier = nn.Identity()
            feat_dim = 512
        else:
            raise ValueError(f"unsupported arch {arch}")
        self.arch, self.feat_dim, self.backbone = arch, feat_dim, backbone
        self.head = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.head(self.backbone(x))

    def embed(self, x):
        return F.normalize(self.backbone(x), dim=1)

    def set_backbone_trainable(self, trainable: bool):
        for p in self.backbone.parameters():
            p.requires_grad = trainable


def make_optimizer(model, name="sgd", lr=0.01, weight_decay=1e-4, backbone_lr_mult=0.1):
    groups = [{"params": model.backbone.parameters(), "lr": lr * backbone_lr_mult},
              {"params": model.head.parameters(), "lr": lr}]
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)
    raise ValueError(name)


def make_scheduler(opt, name, epochs, warmup=3):
    if name == "cosine":   # linear warm-up, then cosine decay to 1% of the base LR
        def f(e):
            if e < warmup:
                return (e + 1) / warmup
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (e - warmup) / max(1, epochs - warmup)))
        return torch.optim.lr_scheduler.LambdaLR(opt, f)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.3, patience=3)
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3), gamma=0.1)
    raise ValueError(name)


def _batches(loader):
    for b in loader:
        yield b[0], b[1]


def train_one_epoch(model, loader, criterion, opt, scaler, device):
    model.train()
    if not any(p.requires_grad for p in model.backbone.parameters()):
        model.backbone.eval()                               # frozen backbone: keep BatchNorm statistics fixed
    tot_loss = tot_correct = n = 0
    for x, y in _batches(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        tot_loss += loss.item() * len(y)
        tot_correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return tot_loss / n, tot_correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    tot_loss = tot_correct = tot_top5 = n = 0
    for x, y in _batches(loader):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            logits = model(x)
        tot_loss += criterion(logits.float(), y).item() * len(y)
        tot_correct += (logits.argmax(1) == y).sum().item()
        k = min(5, logits.shape[1])
        tot_top5 += (logits.topk(k, 1).indices == y[:, None]).any(1).sum().item()
        n += len(y)
    return tot_loss / n, tot_correct / n, tot_top5 / n


@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()
    out = []
    for x, _ in _batches(loader):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            e = model.embed(x.to(device))
        out.append(F.normalize(e.float(), dim=1).cpu())
    return torch.cat(out).numpy()


def reid_metrics(emb: np.ndarray, ids, one_shot_trials: int = 10, seed: int = 0) -> dict:
    """Re-identification of animals from embeddings.

    leave-one-out: every image queries all other images; rank-1/rank-5 = the nearest (top-5) match is the same animal;
                   mAP = mean average precision of the ranked list.
    one-shot:      one random image per animal is 'enrolled' as the gallery, all other images are queries
                   (the realistic deployment scenario), averaged over several random draws.
    """
    ids = np.asarray(ids)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    order = np.argsort(-sim, axis=1)[:, :-1]                       # drop self (last, -inf)
    match = ids[order] == ids[:, None]
    has_pos = match.any(1)
    rank1 = match[:, 0][has_pos].mean()
    rank5 = match[:, :5].any(1)[has_pos].mean()
    cum = np.cumsum(match, 1)
    prec = cum / np.arange(1, match.shape[1] + 1)
    ap = (prec * match).sum(1)[has_pos] / match.sum(1)[has_pos]

    rng = np.random.default_rng(seed)
    uniq = np.unique(ids)
    accs = []
    for _ in range(one_shot_trials):
        gallery = np.array([rng.choice(np.where(ids == a)[0]) for a in uniq])
        q = np.setdiff1d(np.arange(len(ids)), gallery)
        pred = uniq[np.argmax(emb[q] @ emb[gallery].T, axis=1)]
        accs.append((pred == ids[q]).mean())
    return {"rank1": float(rank1), "rank5": float(rank5), "mAP": float(ap.mean()),
            "one_shot_acc": float(np.mean(accs)), "n_images": int(len(ids)), "n_animals": int(len(uniq))}


def fit(model, loaders, cfg: dict, ckpt_dir, device, criterion=None, log=print):
    """Train with per-epoch checkpointing to ckpt_dir (resumes automatically).

    loaders: {"fit": train-images loader, "holdout": closed-set loader, "val_reid": loader of val animals}.
    Best epoch = highest val re-ID rank-1 (generalisation to unseen animals); ties -> lower holdout loss.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    criterion = criterion or nn.CrossEntropyLoss()
    epochs, freeze = cfg["epochs"], cfg.get("freeze_epochs", 3)
    opt = make_optimizer(model, cfg["optimizer"], cfg["lr"], cfg.get("weight_decay", 1e-4))
    sched = make_scheduler(opt, cfg["scheduler"], epochs, warmup=freeze)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    history, start, best_key = [], 0, (-1.0, float("inf"))

    last = ckpt_dir / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"]); scaler.load_state_dict(state["scaler"])
        history, start, best_key = state["history"], state["epoch"] + 1, tuple(state["best_key"])
        log(f"Resumed: {start}/{epochs} epochs already done ({last})")
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    for epoch in range(start, epochs):
        t0 = time.time()
        model.set_backbone_trainable(epoch >= freeze)
        tr_loss, tr_acc = train_one_epoch(model, loaders["fit"], criterion, opt, scaler, device)
        ho_loss, ho_acc, ho_top5 = evaluate(model, loaders["holdout"], criterion, device)
        reid = reid_metrics(extract_embeddings(model, loaders["val_reid"], device),
                            [a for _, a in loaders["val_reid"].dataset.samples], one_shot_trials=3)
        lr_now = opt.param_groups[1]["lr"]
        if cfg["scheduler"] == "plateau":
            sched.step(ho_loss)
        else:
            sched.step()
        row = {"epoch": epoch + 1, "train_loss": tr_loss, "train_acc": tr_acc, "holdout_loss": ho_loss,
               "holdout_acc": ho_acc, "holdout_top5": ho_top5, "val_rank1": reid["rank1"],
               "val_mAP": reid["mAP"], "lr": lr_now, "backbone_frozen": epoch < freeze,
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        key = (reid["rank1"], -ho_loss)
        if key > (best_key[0], -best_key[1]):
            best_key = (reid["rank1"], ho_loss)
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "cfg": cfg}, ckpt_dir / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "history": history, "best_key": list(best_key)},
                   ckpt_dir / "last.pt.tmp")
        (ckpt_dir / "last.pt.tmp").replace(last)
        pd.DataFrame(history).to_csv(ckpt_dir / "history.csv", index=False)
        log(f"ep {epoch+1:3d}/{epochs} | train {tr_loss:.3f}/{tr_acc:.3f} | holdout {ho_loss:.3f}/{ho_acc:.3f} "
            f"| val-animals rank1 {reid['rank1']:.3f} mAP {reid['mAP']:.3f} | lr {lr_now:.2e} | {row['seconds']}s")
    return pd.DataFrame(history)

# ── Frozen-backbone strategy for CPU training ───────────────────────────────────────────────────────
# Full fine-tuning of ResNet50 at 300 px costs about an hour per epoch on a 4-core CPU. With the backbone
# frozen, its output for a given (deterministic) input never changes, so it is computed once per image and
# cached. The classification head is then trained on the cached features in seconds per epoch. This is
# mathematically the same as training the head on top of a frozen backbone in eval mode.

def backbone_only(arch: str, pretrained: bool = True) -> nn.Module:
    """ImageNet backbone with its classifier removed (global-average-pooled features)."""
    return MuzzleNet(arch, n_classes=1, pretrained=pretrained).backbone


@torch.no_grad()
def extract_backbone_features(backbone, loader, device="cpu", log=print, log_every=25):
    backbone.eval()
    feats, n, t0 = [], 0, time.time()
    total = len(loader.dataset)
    for i, (x, _) in enumerate(_batches(loader)):
        x = x.to(device).contiguous(memory_format=torch.channels_last)
        feats.append(backbone(x).float().cpu())
        n += len(x)
        if i % log_every == 0 or n == total:
            el = time.time() - t0
            log(f"  {n:5d}/{total} images | {el:6.0f}s elapsed | ~{el / n * (total - n) / 60:.1f} min left")
    return torch.cat(feats).numpy()


def cached_features(arch, dataset, cache_path, batch_size=32, num_workers=0, device="cpu", log=print):
    """Backbone features for every image of `dataset`, cached to `cache_path` (.npz).

    The cache stores the image keys ("<animal_id>/<file>") and is reused only if they match exactly.
    """
    from torch.utils.data import DataLoader
    cache_path = Path(cache_path)
    keys = [f"{a}/{Path(p).name}" for p, a in dataset.samples]
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        if z["keys"].tolist() == keys:
            log(f"Using cached features {cache_path.name}: {z['feats'].shape}")
            return z["feats"], keys
        log(f"Cache {cache_path.name} is for a different image list; extracting again")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        persistent_workers=num_workers > 0)
    backbone = backbone_only(arch).to(device).to(memory_format=torch.channels_last)
    feats = extract_backbone_features(backbone, loader, device, log)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.stem + ".tmp.npz")
    np.savez(tmp, feats=feats, keys=np.array(keys))
    tmp.replace(cache_path)
    return feats, keys


class FeatureHead(nn.Module):
    """The MuzzleNet classification head, trained on cached backbone features.

    Linear -> BatchNorm -> ReLU -> Dropout -> Linear(n_classes), identical to MuzzleNet.head.
    embed(x) returns the L2-normalised 512-d hidden layer, which is the learned embedding used for
    re-identifying animals that were not in the training set.
    """

    def __init__(self, feat_dim, n_classes, hidden=512, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(feat_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, n_classes)

    def forward(self, x):
        return self.out(self.drop(self.proj(x)))

    def embed(self, x):
        return F.normalize(self.proj(x), dim=1)


def _head_optimizer(model, name, lr, weight_decay):
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(name)


@torch.no_grad()
def head_scores(model, X, y, criterion):
    model.eval()
    logits = model(torch.as_tensor(X))
    y = torch.as_tensor(y)
    k = min(5, logits.shape[1])
    return (criterion(logits, y).item(), (logits.argmax(1) == y).float().mean().item(),
            (logits.topk(k, 1).indices == y[:, None]).any(1).float().mean().item())


@torch.no_grad()
def head_embed(model, X):
    model.eval()
    return model.embed(torch.as_tensor(X)).numpy()


def fit_head(data: dict, cfg: dict, out_dir, criterion=None, log=print, seed=42):
    """Train a FeatureHead on cached features.

    data: {"fit": (X, y), "holdout": (X, y), "val": (X, animal_ids)} with float32 features and int64 labels.
    cfg:  epochs, optimizer ("sgd"/"adam"), lr, scheduler ("cosine"/"plateau"/"step"), weight_decay, batch_size.
    Best epoch = highest val re-ID rank-1 (generalisation to unseen animals); ties -> lower holdout loss.
    Writes best.pt, history.csv and config.json to out_dir; returns (best model, history DataFrame).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    Xf, yf = (torch.as_tensor(a) for a in data["fit"])
    Xh, yh = data["holdout"]
    Xv, idv = data["val"]
    n_classes = int(max(yf.max().item(), np.max(yh)) + 1)
    model = FeatureHead(Xf.shape[1], n_classes, cfg.get("hidden", 512), cfg.get("dropout", 0.3))
    criterion = criterion or nn.CrossEntropyLoss()
    opt = _head_optimizer(model, cfg["optimizer"], cfg["lr"], cfg.get("weight_decay", 1e-4))
    sched = make_scheduler(opt, cfg["scheduler"], cfg["epochs"], warmup=cfg.get("warmup", 3))
    g = torch.Generator().manual_seed(seed)
    bs = cfg.get("batch_size", 64)
    history, best_key, best_state = [], None, None
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    for epoch in range(cfg["epochs"]):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xf), generator=g)
        tot_loss = tot_correct = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:                                   # BatchNorm needs at least two samples
                continue
            logits = model(Xf[idx])
            loss = criterion(logits, yf[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(idx)
            tot_correct += (logits.argmax(1) == yf[idx]).sum().item()
        tr_loss, tr_acc = tot_loss / len(Xf), tot_correct / len(Xf)
        ho_loss, ho_acc, ho_top5 = head_scores(model, Xh, yh, nn.CrossEntropyLoss())
        reid = reid_metrics(head_embed(model, Xv), idv, one_shot_trials=3)
        lr_now = opt.param_groups[0]["lr"]
        sched.step(ho_loss) if cfg["scheduler"] == "plateau" else sched.step()
        history.append({"epoch": epoch + 1, "train_loss": tr_loss, "train_acc": tr_acc, "holdout_loss": ho_loss,
                        "holdout_acc": ho_acc, "holdout_top5": ho_top5, "val_rank1": reid["rank1"],
                        "val_mAP": reid["mAP"], "lr": lr_now, "seconds": round(time.time() - t0, 2)})
        key = (reid["rank1"], -ho_loss)
        if best_key is None or key > best_key:
            best_key = key
            best_state = {"model": {k: v.clone() for k, v in model.state_dict().items()}, "epoch": epoch + 1}
        if (epoch + 1) % 10 == 0 or epoch == 0:
            log(f"ep {epoch + 1:3d}/{cfg['epochs']} | train {tr_loss:.3f}/{tr_acc:.3f} | holdout {ho_loss:.3f}/{ho_acc:.3f}"
                f" | val-animals rank1 {reid['rank1']:.3f} mAP {reid['mAP']:.3f} | lr {lr_now:.1e}")
    hist = pd.DataFrame(history)
    hist.to_csv(out_dir / "history.csv", index=False)
    torch.save({**best_state, "cfg": cfg, "feat_dim": int(Xf.shape[1]), "n_classes": n_classes}, out_dir / "best.pt")
    model.load_state_dict(best_state["model"])
    log(f"best epoch {best_state['epoch']} (val rank-1 {best_key[0]:.3f})")
    return model, hist
