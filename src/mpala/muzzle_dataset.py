"""PyTorch Dataset for the MPALA muzzle dataset (one folder per animal)."""
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

from mpala.config import NUM_WORKERS

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def default_transform(size: int = 300):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class MuzzleDataset(Dataset):
    """Iterates over <root>/<animal_id>/<image> folders.

    Args:
        root: folder containing one sub-folder per animal.
        animal_ids: optional iterable — only these animals are included.
        files: optional iterable of relative paths "<animal_id>/<file>" — only these files are included
               (used to honour quality exclusions from the manifest).
        transform: torchvision transform applied to the PIL image.
        label_map: {animal_id: int}. Defaults to sorted animals of this dataset. Unknown animals -> -1.
        return_meta: if True, __getitem__ returns (image, label, {"animal_id", "path"}).
    """

    def __init__(self, root, animal_ids=None, files=None, transform=None, label_map=None, return_meta=False):
        self.root = Path(root)
        allowed_ids = set(map(str, animal_ids)) if animal_ids is not None else None
        allowed_files = set(map(str, files)) if files is not None else None
        self.samples = []
        for animal_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            aid = animal_dir.name
            if allowed_ids is not None and aid not in allowed_ids:
                continue
            for f in sorted(animal_dir.iterdir()):
                if f.suffix.lower() not in IMG_EXTS:
                    continue
                if allowed_files is not None and f"{aid}/{f.name}" not in allowed_files:
                    continue
                self.samples.append((f, aid))
        if not self.samples:
            raise RuntimeError(f"No images found under {self.root} with the given filters")
        self.animal_ids = sorted({a for _, a in self.samples})
        self.label_map = dict(label_map) if label_map is not None else {a: i for i, a in enumerate(self.animal_ids)}
        self.transform = transform or default_transform()
        self.return_meta = return_meta

    @classmethod
    def from_split(cls, root, split_csv, split, **kwargs):
        """Build the dataset for one split ('train'/'val'/'test') of split_manifest.csv."""
        df = pd.read_csv(split_csv, dtype={"animal_id": str})
        df = df[df["split"] == split]
        files = [f"{a}/{Path(p).name}" for a, p in zip(df["animal_id"], df["filepath"])]
        return cls(root, animal_ids=df["animal_id"].unique(), files=files, **kwargs)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, aid = self.samples[idx]
        with Image.open(path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        img = self.transform(img)
        label = self.label_map.get(aid, -1)
        if self.return_meta:
            return img, label, {"animal_id": aid, "path": str(path)}
        return img, label

    def class_counts(self) -> dict:
        """{animal_id: n_images} — used for the weighted cross-entropy in Week 3."""
        counts = {}
        for _, a in self.samples:
            counts[a] = counts.get(a, 0) + 1
        return counts

    def targets(self):
        return [self.label_map.get(a, -1) for _, a in self.samples]


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_dataloaders(root, split_csv, batch_size=32, img_size=300, num_workers=NUM_WORKERS, seed=42,
                     train_transform=None, eval_transform=None, return_meta=False):
    """Returns ({split: DataLoader}, {split: Dataset}). Val/test reuse the TRAIN label_map."""
    g = torch.Generator().manual_seed(seed)
    splits = pd.read_csv(split_csv)["split"].unique()
    train = MuzzleDataset.from_split(root, split_csv, "train",
                                     transform=train_transform or default_transform(img_size),
                                     return_meta=return_meta)
    datasets = {"train": train}
    for s in ("val", "test"):
        if s in splits:
            datasets[s] = MuzzleDataset.from_split(root, split_csv, s, label_map=train.label_map,
                                                   transform=eval_transform or default_transform(img_size),
                                                   return_meta=return_meta)
    loaders = {
        s: DataLoader(d, batch_size=batch_size, shuffle=(s == "train"), num_workers=num_workers,
                      worker_init_fn=seed_worker, generator=g, pin_memory=torch.cuda.is_available(),
                      persistent_workers=num_workers > 0)
        for s, d in datasets.items()
    }
    return loaders, datasets