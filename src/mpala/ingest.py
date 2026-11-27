"""Download the Roboflow export and rebuild it as one folder per animal.

Roboflow splits its export into train/valid/test at random *by image*, which scatters photos of
the same cow across splits. This module ignores that split: it pools every exported image, works
out its ``animal_id`` from the Roboflow tag, and writes ``by_animal/<animal_id>/<file>`` plus the
matching YOLO label in ``labels_by_animal/<animal_id>/<stem>.txt``.
"""
import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from mpala import config

GENERIC_TAGS = {"cow", "cattle"}      # Roboflow tags that describe the species, not the animal

# Roboflow export names look like  cattle_L32_4_jpg.rf.<hash>.jpg  or  IMG_1234_HEIC.rf.<hash>.jpg
RF_SUFFIX = re.compile(r"_(?P<ext>[A-Za-z0-9]{2,5})\.rf\.[0-9a-f]+$")
# cattle_<animal_id>_<n>  — the naming convention used during annotation
CATTLE_NAME = re.compile(r"^(?:cattle|cow)[_\- ]+(?P<aid>[A-Za-z0-9]+)[_\- ]+(?P<idx>\d+)$", re.I)
# 20261107_090627 / 20261107_090627(1) — smartphone camera timestamp names
TIMESTAMP_NAME = re.compile(r"^(?P<ts>\d{8}_\d{6})(?:\(\d+\))?$")


def norm_key(name: str) -> str:
    """Case- and punctuation-insensitive key, so an export name can be joined to the project name."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def original_stem_and_ext(export_path: Path):
    """'cattle_L32_4_jpg.rf.ab12.jpg' -> ('cattle_L32_4', 'jpg'); falls back to the export stem."""
    m = RF_SUFFIX.search(export_path.stem)
    if not m:
        return export_path.stem, export_path.suffix.lstrip(".")
    return export_path.stem[:m.start()], m.group("ext")


def animal_id_from_filename(stem: str):
    m = CATTLE_NAME.match(stem)
    return m.group("aid") if m else None


def timestamp_from_filename(stem: str):
    """Capture time encoded in smartphone filenames (Roboflow strips EXIF, so this is the only source)."""
    m = TIMESTAMP_NAME.match(stem)
    if not m:
        return None
    try:
        return datetime.strptime(m.group("ts"), "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def safe_dirname(aid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(aid)).strip("_")


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link when possible (no extra disk space), otherwise copy."""
    if dst.exists():
        dst.unlink()
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def download_export(export_dir: Path, version: int = config.ROBOFLOW_VERSION,
                    fmt: str = config.EXPORT_FORMAT, force: bool = False):
    """Download the Roboflow dataset version once; later calls reuse the files on disk.

    Returns (roboflow project, version object, class names).
    """
    from roboflow import Roboflow

    rf = Roboflow(api_key=config.roboflow_api_key())
    project = rf.workspace(config.ROBOFLOW_WORKSPACE).project(config.ROBOFLOW_PROJECT)
    ver = project.version(version)
    if force or not (export_dir / "data.yaml").exists():
        ver.download(fmt, location=str(export_dir), overwrite=True)
    with open(export_dir / "data.yaml") as f:
        names = yaml.safe_load(f)["names"]
    class_names = list(names.values()) if isinstance(names, dict) else list(names)
    return project, ver, class_names


def fetch_tags(project, cache_path: Path = None, refresh: bool = False) -> pd.DataFrame:
    """One row per project image: name, tags, Roboflow split. Cached to CSV to avoid repeated API calls."""
    if cache_path is not None and cache_path.exists() and not refresh:
        df = pd.read_csv(cache_path, dtype=str, keep_default_na=False)
        df["tags"] = df["tags"].map(lambda s: [t for t in s.split("|") if t])
        return df
    rows = []
    for page in project.search_all(limit=100, fields=["id", "name", "tags", "split"]):
        rows.extend(page)
    df = pd.DataFrame({"id": [r.get("id") for r in rows],
                       "name": [r.get("name", "") for r in rows],
                       "tags": [r.get("tags") or [] for r in rows],
                       "rf_split": [r.get("split") for r in rows]})
    if cache_path is not None:
        df.assign(tags=df["tags"].map("|".join)).to_csv(cache_path, index=False)
    return df


def build_by_animal(export_dir: Path, tags_df: pd.DataFrame, by_animal_dir: Path, labels_dir: Path,
                    id_corrections: dict = None) -> pd.DataFrame:
    """Pool every exported image into by_animal/<animal_id>/ and return the ingest log (one row per export file).

    id_corrections: {wrong_tag: right_id} for tags confirmed to be typos. Corrected images are logged
    with status 'tag_corrected' so every relabel is traceable.
    """
    id_corrections = id_corrections or {}
    tags_by_key = {}
    for name, tags in zip(tags_df["name"], tags_df["tags"]):
        stem = Path(name).stem
        tags_by_key.setdefault(norm_key(stem), []).append(tags)

    for d in (by_animal_dir, labels_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    seen, log = set(), []
    split_dirs = sorted(p for p in export_dir.iterdir() if (p / "images").is_dir())
    for split_dir in split_dirs:
        for img in sorted((split_dir / "images").iterdir()):
            if img.suffix.lower() not in config.IMG_EXTS:
                continue
            stem, orig_ext = original_stem_and_ext(img)
            key = norm_key(stem)
            row = {"export_file": img.name, "rf_split": split_dir.name, "original_stem": stem,
                   "original_ext": orig_ext.lower()}
            if key in seen:                      # a Roboflow augmentation copy of a photo already ingested
                log.append({**row, "status": "duplicate_augmented_copy"})
                continue
            seen.add(key)

            tag_ids = sorted({t for ts in tags_by_key.get(key, []) for t in ts if t.lower() not in GENERIC_TAGS})
            fn_id = animal_id_from_filename(stem)
            if len(tag_ids) == 1:
                aid, src = tag_ids[0], "tag"
            elif fn_id:
                aid, src = fn_id, "filename"
            else:
                log.append({**row, "status": "no_animal_id", "tag_ids": "|".join(tag_ids)})
                continue

            if aid in id_corrections:
                aid, status = id_corrections[aid], "tag_corrected"
            elif len(tag_ids) > 1:
                status = "multiple_id_tags"
            elif fn_id and tag_ids and fn_id.lower() != aid.lower():
                status = "tag_filename_mismatch"
            else:
                status = "ok"

            aid = safe_dirname(aid)
            # Keep the exported file's real extension: Roboflow re-encodes HEIC/PNG uploads as JPEG.
            filename = f"{stem}{img.suffix.lower()}"
            (by_animal_dir / aid).mkdir(exist_ok=True)
            _link_or_copy(img, by_animal_dir / aid / filename)
            lbl = split_dir / "labels" / f"{img.stem}.txt"
            if lbl.exists():
                (labels_dir / aid).mkdir(exist_ok=True)
                _link_or_copy(lbl, labels_dir / aid / f"{stem}.txt")
            ts = timestamp_from_filename(stem)
            log.append({**row, "filename": filename, "animal_id": aid, "id_source": src, "filename_id": fn_id,
                        "tag_ids": "|".join(tag_ids), "filename_timestamp": ts, "status": status})
    return pd.DataFrame(log)


def parse_yolo_label(path: Path):
    """List of (cls, cx, cy, w, h), normalised. Polygons are reduced to their bounding box. None if no file."""
    if not path.exists():
        return None
    boxes = []
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c, nums = int(float(v[0])), list(map(float, v[1:]))
        if len(nums) == 4:
            boxes.append((c, *nums))
        else:
            xs, ys = nums[0::2], nums[1::2]
            boxes.append((c, (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)))
    return boxes
