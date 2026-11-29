"""Draw the report's Section 4 diagram: data -> animal-level split -> which metric each part feeds.

Run: uv run python scripts/draw_split_diagram.py  ->  report/figures/split_protocol.png (+ .svg)
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

C = {"data": "#e8e8e8", "train": "#cfe3f7", "val": "#fde2c4", "test": "#f7cfd4",
     "metric": "#ffffff", "edge": "#333333"}

fig, ax = plt.subplots(figsize=(12, 7.2))
ax.set_xlim(0, 12)
ax.set_ylim(0, 7.2)
ax.axis("off")


def box(x, y, w, h, text, color, bold=False, size=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=color, ec=C["edge"], lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(x0, y0, x1, y1, label=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
                                 lw=1.2, color=C["edge"]))
    if label:
        ax.text((x0 + x1) / 2 + 0.08, (y0 + y1) / 2, label, fontsize=8.5, style="italic",
                va="center")


# Row 1: pooled data
box(3.5, 6.2, 5, 0.8, "Pooled dataset: 4,986 images · 242 animals\n(Roboflow's random image split discarded)",
    C["data"], bold=True)

# Row 2: animal-level split
ys = 4.55
box(0.3, ys, 3.6, 1.0, "TRAIN animals\n169 animals · 3,477 images (70 %)", C["train"], bold=True)
box(4.2, ys, 3.6, 1.0, "VAL animals\n34 animals · 747 images (15 %)", C["val"], bold=True)
box(8.1, ys, 3.6, 1.0, "TEST animals\n39 animals · 762 images (15 %)", C["test"], bold=True)
for cx in (2.1, 6.0, 9.9):
    arrow(6.0, 6.2, cx, ys + 1.0)
ax.text(6.0, 5.85, "split by animal_id · seed 42 · zero ID / MD5 overlap (verified)",
        ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=1))

# Row 3: train animals split by image
yf = 2.75
box(0.1, yf, 1.9, 0.95, "fit\n80 % of each\nanimal's images", C["train"], size=9)
box(2.2, yf, 1.9, 0.95, "holdout\n20 % of each\nanimal's images", C["train"], size=9)
arrow(1.4, ys, 1.05, yf + 0.95)
arrow(2.8, ys, 3.15, yf + 0.95)
ax.text(2.1, 4.1, "image-level\n80 / 20", ha="center", fontsize=8.5, style="italic")

# Row 4: what each part feeds
ym = 0.35
box(0.1, ym, 4.0, 1.6,
    "Closed-set classification\n(known cows)\n\nholdout acc · top-5 · balanced acc\nsmallest-25 % acc · loss curves",
    C["metric"], size=9)
box(4.4, ym, 3.2, 1.6,
    "Re-ID on unseen cows\n\nchoose epoch & model\n(rank-1 on val)\nused many times",
    C["metric"], size=9)
box(8.0, ym, 3.9, 1.6,
    "Re-ID on unseen cows\n\nrank-1 · rank-5 · mAP · one-shot\nreported ONCE, never tuned on",
    C["metric"], size=9)
arrow(1.05, yf, 1.05, ym + 1.6, "trains model")
arrow(3.15, yf, 3.15, ym + 1.6, "scores it")
arrow(6.0, ys, 6.0, ym + 1.6, "nearest neighbour on\nL2-normalised embeddings")
arrow(9.9, ys, 9.9, ym + 1.6, "same matching")

for ext in ("png", "svg"):
    fig.savefig(OUT / f"split_protocol.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print("saved", OUT / "split_protocol.png")
