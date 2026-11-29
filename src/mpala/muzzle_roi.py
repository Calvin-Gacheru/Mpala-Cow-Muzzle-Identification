"""Muzzle ROI utilities: YOLO-based detection and square cropping to a fixed size.

The crop is always cut from the full-resolution photo, so the 300 x 300 output keeps as much ridge detail as possible.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def load_rgb(path) -> Image.Image:
    """Open an image with EXIF orientation applied (the same orientation the labels use)."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    return ((cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h)


def square_box(xyxy, img_w, img_h, pad=0.10):
    """Expand a box by `pad` on each side, make it square and shift it to stay inside the image."""
    x0, y0, x1, y1 = xyxy
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    side = min(side, max(img_w, img_h))
    half = side / 2
    cx = min(max(cx, half), img_w - half) if side <= img_w else img_w / 2
    cy = min(max(cy, half), img_h - half) if side <= img_h else img_h / 2
    return (cx - half, cy - half, cx + half, cy + half)


def crop_square(img: Image.Image, xyxy, size=300, pad=0.10) -> Image.Image:
    """Square crop around the box, resized to size × size (out-of-image area is black)."""
    box = square_box(xyxy, *img.size, pad=pad)
    return img.crop(tuple(int(round(v)) for v in box)).resize((size, size), Image.LANCZOS)


def center_box(img_w, img_h, frac=0.6):
    s = frac * min(img_w, img_h)
    return (img_w / 2 - s / 2, img_h / 2 - s / 2, img_w / 2 + s / 2, img_h / 2 + s / 2)


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class MuzzleCropper:
    """Full ROI step: PIL image(s) -> highest-confidence muzzle box -> size × size crop."""

    def __init__(self, weights, conf=0.25, imgsz=320, size=300, pad=0.10, device="cpu"):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.conf, self.imgsz, self.size, self.pad, self.device = conf, imgsz, size, pad, device

    def detect(self, images):
        """List of PIL images -> list of (xyxy or None, confidence)."""
        results = self.model.predict(images, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)
        out = []
        for r in results:
            if len(r.boxes):
                i = int(r.boxes.conf.argmax())
                out.append((tuple(float(v) for v in r.boxes.xyxy[i].tolist()), float(r.boxes.conf[i])))
            else:
                out.append((None, 0.0))
        return out

    def __call__(self, img: Image.Image):
        """Returns (crop or None, box, confidence)."""
        box, conf = self.detect([img])[0]
        return (crop_square(img, box, self.size, self.pad) if box else None), box, conf

def pretrained_yolo(name: str = "yolov5nu.pt"):
    """Path to COCO-pretrained Ultralytics weights, downloaded once into <DATA_ROOT>/weights (not the project)."""
    from ultralytics.utils.downloads import attempt_download_asset
    from mpala.config import DATA_ROOT
    target = DATA_ROOT / "weights" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        attempt_download_asset(str(target))
    return target


def downscaled_copy(src, dst, max_side: int = 640, quality: int = 95) -> tuple:
    """Write an EXIF-upright copy of `src` whose longest side is at most `max_side`. Returns the original (W, H).

    YOLO labels are normalised to the image size, so they stay valid. Decoding a 24-megapixel JPEG on every
    training step is the main CPU cost; detector training uses these small copies instead.
    """
    with Image.open(src) as im:
        im.draft("RGB", (max_side * 2, max_side * 2))          # fast reduced-scale JPEG decode
        im = ImageOps.exif_transpose(im).convert("RGB")
        size = im.size
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        im.save(dst, quality=quality)
    return size
