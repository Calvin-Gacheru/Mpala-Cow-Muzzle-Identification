"""Heavy data augmentation simulating farm conditions (Week 3).

Order: resize -> camera-level corruptions (geometry, lighting, blur, sensor noise) -> CLAHE + unsharp enhancement
-> occlusion (blackout) -> tensor. Corruptions come before enhancement because in the field they happen in the camera,
and deployment applies the same enhancement to whatever the camera produced. Blackout comes after so occluders stay black.
"""
import random

import numpy as np
from PIL import Image, ImageDraw
from torchvision import transforms as T

from mpala.muzzle_preprocess import MuzzleEnhance, IMAGENET_MEAN, IMAGENET_STD


class SaltPepperNoise:
    """Sets a random fraction `amount` of pixels to pure black (pepper) or white (salt)."""

    def __init__(self, amount=(0.005, 0.03), salt_ratio=0.5):
        self.amount, self.salt_ratio = amount, salt_ratio

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img.convert("RGB"))
        a = random.uniform(*self.amount)
        r = np.random.random(arr.shape[:2])
        arr[r < a * (1 - self.salt_ratio)] = 0
        arr[(r >= a * (1 - self.salt_ratio)) & (r < a)] = 255
        return Image.fromarray(arr)

    def __repr__(self):
        return f"SaltPepperNoise(amount={self.amount})"


class BlackoutMask:
    """Pastes 1–n black squares (mud, feed, a hand, the edge of the crush) of 10–25% of the image side."""

    def __init__(self, n=(1, 3), size=(0.10, 0.25)):
        self.n, self.size = n, size

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.copy()
        W, H = img.size
        draw = ImageDraw.Draw(img)
        for _ in range(random.randint(*self.n)):
            s = int(random.uniform(*self.size) * min(W, H))
            x, y = random.randint(0, W - s), random.randint(0, H - s)
            draw.rectangle([x, y, x + s, y + s], fill=(0, 0, 0))
        return img

    def __repr__(self):
        return f"BlackoutMask(n={self.n}, size={self.size})"


def augmentation_steps(p_blur=0.3, p_noise=0.3):
    """Named camera-level augmentations (before enhancement)."""
    return {
        "horizontal flip": T.RandomHorizontalFlip(p=0.5),
        "rotation ±15°": T.RandomRotation(15, interpolation=T.InterpolationMode.BILINEAR, fill=0),
        "brightness/colour jitter": T.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.2, hue=0.02),
        "Gaussian blur": T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=p_blur),
        "salt & pepper": T.RandomApply([SaltPepperNoise()], p=p_noise),
    }


def build_train_transform(size=300, enhance_params=None, augment=True, p_blackout=0.5, normalize=True):
    """Training transform. augment=False reproduces the Week 2 evaluation transform exactly."""
    steps = [T.Resize((size, size))]
    if augment:
        steps += list(augmentation_steps().values())
    if enhance_params is not None:
        steps.append(MuzzleEnhance(**enhance_params))
    if augment:
        steps.append(T.RandomApply([BlackoutMask()], p=p_blackout))
    steps.append(T.ToTensor())
    if normalize:
        steps.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(steps)
