"""Leakage-free train/val/test split of the MPALA muzzle dataset, grouped by animal_id.

Every image of a given animal goes to exactly one split, so the model is always evaluated
on animals it has never seen during training.
"""
import argparse
import json
import random
from itertools import combinations
from pathlib import Path

import pandas as pd

SPLITS = ("train", "val", "test")


def split_animals(counts: dict, fracs=(0.70, 0.15, 0.15), seed: int = 42) -> dict:
    """Assign each animal_id to a split.

    counts: {animal_id: n_images}. fracs: target share of IMAGES per split (train, val, test);
    a fraction of 0 disables that split. Animals are visited in seeded random order and each one
    goes to the split currently furthest below its image target.
    """
    if abs(sum(fracs) - 1.0) > 1e-6:
        raise ValueError(f"fractions must sum to 1, got {fracs}")
    active = [s for s, f in zip(SPLITS, fracs) if f > 0]
    if len(counts) < len(active):
        raise ValueError(f"need at least {len(active)} animals, got {len(counts)}")
    total = sum(counts.values())
    target = {s: f * total for s, f in zip(SPLITS, fracs) if f > 0}
    filled = {s: 0 for s in active}

    ids = sorted(counts)
    random.Random(seed).shuffle(ids)
    assignment = {}
    for aid in ids:
        # relative deficit: 1.0 = empty, <= 0 = full. Ties -> held-out splits first.
        best = max(reversed(active), key=lambda s: (target[s] - filled[s]) / target[s])
        assignment[aid] = best
        filled[best] += counts[aid]
    return assignment


def verify_split(df: pd.DataFrame, n_expected: int = None) -> list:
    """Hard checks for leakage. Returns human-readable report lines; raises AssertionError on failure."""
    report = []
    assert df["split"].isin(SPLITS).all(), "rows with an unknown split label"
    assert not df["filepath"].duplicated().any(), "a file is assigned more than once"
    if n_expected is not None:
        assert len(df) == n_expected, f"{n_expected - len(df)} images were dropped by the split"
    report.append(f"PASS  every image assigned exactly once ({len(df)} images)")

    groups = {s: g for s, g in df.groupby("split")}
    for a, b in combinations(sorted(groups), 2):
        shared = set(groups[a]["animal_id"]) & set(groups[b]["animal_id"])
        assert not shared, f"animal_id overlap between {a} and {b}: {sorted(shared)[:10]}"
        report.append(f"PASS  0 shared animal_ids between {a} and {b}")
        if "md5" in df:
            same = set(groups[a]["md5"]) & set(groups[b]["md5"])
            assert not same, f"{len(same)} identical images (md5) shared between {a} and {b}"
            report.append(f"PASS  0 identical images (md5) between {a} and {b}")

    n_split_per_animal = df.groupby("animal_id")["split"].nunique()
    assert (n_split_per_animal == 1).all(), "an animal appears in more than one split"
    report.append(f"PASS  each of {len(n_split_per_animal)} animals lives in exactly one split")
    return report


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    s = df.groupby("split").agg(animals=("animal_id", "nunique"), images=("filepath", "size"))
    s["image_share"] = (s["images"] / s["images"].sum()).round(3)
    s["animal_share"] = (s["animals"] / s["animals"].sum()).round(3)
    return s.reindex([x for x in SPLITS if x in s.index])


def make_split(manifest: pd.DataFrame, fracs=(0.70, 0.15, 0.15), seed: int = 42,
               min_images: int = 4, out_dir=None):
    """Filter -> split -> verify -> (optionally) write files. Returns (split_df, report_lines)."""
    df = manifest.copy()
    if "keep" in df:
        df = df[df["keep"].astype(bool)]
    df["animal_id"] = df["animal_id"].astype(str)
    counts = df.groupby("animal_id").size()
    df = df[df["animal_id"].isin(counts.index[counts >= min_images])]
    counts = df.groupby("animal_id").size().to_dict()

    assignment = split_animals(counts, fracs, seed)
    df["split"] = df["animal_id"].map(assignment)
    report = verify_split(df, n_expected=len(df))
    summary = summarize(df)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "split_manifest.csv", index=False)
        for s in summary.index:
            df[df["split"] == s].to_csv(out / f"{s}.csv", index=False)
        meta = {
            "seed": seed, "fractions": dict(zip(SPLITS, fracs)), "min_images_per_animal": min_images,
            "animals": {s: sorted(a for a, v in assignment.items() if v == s) for s in summary.index},
            "summary": summary.reset_index().to_dict(orient="records"),
        }
        (out / "splits.json").write_text(json.dumps(meta, indent=2))
        (out / "verification_report.txt").write_text(
            "\n".join(report) + "\n\n" + summary.to_string() + "\n")
    return df, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, help="CSV with at least filepath, animal_id (md5/keep optional)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--train", type=float, default=0.70)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-images", type=int, default=4)
    a = p.parse_args()
    df, report = make_split(pd.read_csv(a.manifest, dtype={"animal_id": str}),
                            (a.train, a.val, a.test), a.seed, a.min_images, a.out_dir)
    print("\n".join(report))
    print(summarize(df).to_string())


if __name__ == "__main__":
    main()