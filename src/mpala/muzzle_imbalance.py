"""Class-imbalance handling: weight vectors for Weighted Cross-Entropy and per-class evaluation."""
import numpy as np
import pandas as pd
import torch


def class_weights(counts, scheme: str = "inverse", beta: float = 0.999) -> torch.Tensor:
    """Per-class loss weights from image counts (ordered by class index), normalised to mean 1.

    inverse      : w_c = N / (C * n_c)                 — fully inverse-proportional to class size
    inverse_sqrt : w_c ∝ 1 / sqrt(n_c)                 — softer re-weighting
    effective    : w_c ∝ (1 - β) / (1 - β^n_c)         — "effective number of samples" (Cui et al., CVPR 2019)
    none         : w_c = 1                             — plain cross-entropy

    Note: nn.CrossEntropyLoss(weight=w, reduction="mean") divides by the sum of the weights of the samples in the
    batch, so only the *relative* weights matter; normalising to mean 1 just makes them easy to read.
    """
    n = np.asarray(counts, dtype=np.float64)
    if (n <= 0).any():
        raise ValueError("every class needs at least one training image")
    if scheme == "inverse":
        w = n.sum() / (len(n) * n)
    elif scheme == "inverse_sqrt":
        w = 1.0 / np.sqrt(n)
    elif scheme == "effective":
        w = (1.0 - beta) / (1.0 - np.power(beta, n))
    elif scheme == "none":
        w = np.ones_like(n)
    else:
        raise ValueError(scheme)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def counts_in_label_order(dataset) -> np.ndarray:
    """Image count per class index for a MuzzleDataset (uses its label_map)."""
    counts = dataset.class_counts()
    inv = sorted(dataset.label_map.items(), key=lambda kv: kv[1])
    return np.array([counts.get(aid, 0) for aid, _ in inv])


def per_class_report(y_true, y_pred, train_counts) -> pd.DataFrame:
    """Recall per class plus its training-set size and size quartile (Q1 = smallest classes)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rows = []
    for c in np.unique(y_true):
        m = y_true == c
        rows.append({"class": int(c), "n_train": int(train_counts[c]), "n_eval": int(m.sum()),
                     "recall": float((y_pred[m] == c).mean())})
    df = pd.DataFrame(rows)
    df["size_quartile"] = pd.qcut(df["n_train"].rank(method="first"), 4, labels=["Q1 (smallest)", "Q2", "Q3", "Q4 (largest)"])
    return df


def imbalance_metrics(y_true, y_pred, train_counts) -> dict:
    """accuracy, balanced accuracy (mean per-class recall) and accuracy on the 25% smallest classes."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rep = per_class_report(y_true, y_pred, train_counts)
    minority = set(rep.loc[rep["size_quartile"] == "Q1 (smallest)", "class"])
    m = np.isin(y_true, list(minority))
    return {"acc": float((y_true == y_pred).mean()),
            "balanced_acc": float(rep["recall"].mean()),
            "minority_acc": float((y_true[m] == y_pred[m]).mean()) if m.any() else float("nan")}
