"""Muzzle enhancement transforms: CLAHE (contrast) + unsharp mask (ridge/bead sharpening).

All transforms take and return PIL RGB images, so they compose with torchvision.transforms.
"""
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms as T

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class CLAHE:
    """Contrast-Limited Adaptive Histogram Equalization on the L channel of LAB."""

    def __init__(self, clip_limit: float = 2.0, tile_grid: int = 8):
        self.clip_limit, self.tile_grid = float(clip_limit), int(tile_grid)
        self._clahe = None                      # created lazily: cv2 objects can't be pickled to workers

    def __call__(self, img: Image.Image) -> Image.Image:
        if self._clahe is None:
            self._clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=(self.tile_grid, self.tile_grid))
        lab = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2LAB)
        lab[..., 0] = self._clahe.apply(lab[..., 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))

    def __getstate__(self):
        return {"clip_limit": self.clip_limit, "tile_grid": self.tile_grid, "_clahe": None}

    def __repr__(self):
        return f"CLAHE(clip_limit={self.clip_limit}, tile_grid={self.tile_grid})"


class UnsharpMask:
    """sharp = img + amount * (img - blur(img, sigma)); pixels whose detail is below `threshold` are unchanged."""

    def __init__(self, sigma: float = 1.5, amount: float = 1.0, threshold: int = 0):
        self.sigma, self.amount, self.threshold = float(sigma), float(amount), int(threshold)

    def __call__(self, img: Image.Image) -> Image.Image:
        x = np.asarray(img.convert("RGB")).astype(np.float32)
        blur = cv2.GaussianBlur(x, (0, 0), self.sigma)
        detail = x - blur
        sharp = x + self.amount * detail
        if self.threshold > 0:
            sharp = np.where(np.abs(detail) < self.threshold, x, sharp)
        return Image.fromarray(np.clip(sharp, 0, 255).astype(np.uint8))

    def __repr__(self):
        return f"UnsharpMask(sigma={self.sigma}, amount={self.amount}, threshold={self.threshold})"


class MuzzleEnhance:
    """CLAHE followed by unsharp masking (either can be disabled)."""

    def __init__(self, clip_limit=2.0, tile_grid=8, sigma=1.5, amount=1.0, threshold=0,
                 use_clahe=True, use_sharpen=True):
        self.steps = ([CLAHE(clip_limit, tile_grid)] if use_clahe else []) + \
                     ([UnsharpMask(sigma, amount, threshold)] if use_sharpen else [])

    def __call__(self, img):
        for s in self.steps:
            img = s(img)
        return img

    def __repr__(self):
        return "MuzzleEnhance(" + ", ".join(map(repr, self.steps)) + ")"


def build_transform(size=300, enhance=True, params=None, augment=None, normalize=True):
    """Resize -> [enhancement] -> [augmentation] -> tensor -> [ImageNet normalisation].

    `augment` is an optional list of PIL-level transforms (used from Week 3 on).
    """
    steps = [T.Resize((size, size))]
    if enhance:
        steps.append(MuzzleEnhance(**(params or {})))
    steps += list(augment or [])
    steps.append(T.ToTensor())
    if normalize:
        steps.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(steps)


def sharpness(img: Image.Image) -> float:
    """Variance of the Laplacian of the grey image — a standard focus / fine-detail measure."""
    g = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def rms_contrast(img: Image.Image) -> float:
    g = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return float(g.std())