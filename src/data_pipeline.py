"""EuroSAT RGB download, extraction, validation, duplicate hashing, and splitting."""

import hashlib
from pathlib import Path
from typing import Dict, List
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
import requests
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.config import CLASSES, EUROSAT_URL, PROCESSED_DIR, RAW_DIR, get_logger

logger = get_logger(__name__)


def download_and_extract_eurosat(raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """Download and extract EuroSAT_RGB.zip (27,000 Sentinel-2 64x64 RGB patches)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = raw_dir / "EuroSAT_RGB"
    if extract_dir.exists() and any(extract_dir.iterdir()) and not force:
        return extract_dir

    zip_path = raw_dir / "EuroSAT_RGB.zip"
    if not zip_path.exists() or force:
        logger.info("Downloading EuroSAT_RGB.zip from %s", EUROSAT_URL)
        resp = requests.get(EUROSAT_URL, timeout=180)
        resp.raise_for_status()
        zip_path.write_bytes(resp.content)

    logger.info("Extracting %s into %s", zip_path, raw_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    return extract_dir


def _dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) for near-duplicate image detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def validate_and_split_eurosat(
    eurosat_dir: Path = RAW_DIR / "EuroSAT_RGB",
    processed_dir: Path = PROCESSED_DIR,
    seed: int = 42,
) -> Dict[str, object]:
    """Validate image dimensions/channels, detect duplicates, and build 70/15/15 splits."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, object]] = []
    invalid_count = 0
    unexpected_shapes = 0

    for cls_name in CLASSES:
        cls_dir = eurosat_dir / cls_name
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.glob("*.jpg")):
            try:
                raw_bytes = p.read_bytes()
                md5 = hashlib.md5(raw_bytes).hexdigest()
                with Image.open(p) as im:
                    w, h = im.size
                    mode = im.mode
                    if (w, h) != (64, 64) or mode != "RGB":
                        unexpected_shapes += 1
                    dh = _dhash(im)
                records.append(
                    {
                        "rel_path": str(p.relative_to(eurosat_dir)),
                        "abs_path": str(p),
                        "label": cls_name,
                        "label_idx": CLASSES.index(cls_name),
                        "width": w,
                        "height": h,
                        "mode": mode,
                        "md5": md5,
                        "dhash": f"{dh:016x}",
                    }
                )
            except Exception:
                invalid_count += 1

    df = pd.DataFrame(records)
    exact_dups = int(df["md5"].duplicated().sum())
    near_dups_dhash = int(df["dhash"].duplicated().sum())

    # Group by md5 so any exact duplicates stay in the same split (prevents leakage)
    # Stratified 70 / 15 / 15 split
    unique_md5 = df.drop_duplicates("md5")
    tr_idx, tmp_idx = train_test_split(
        unique_md5.index,
        test_size=0.30,
        stratify=unique_md5["label"],
        random_state=seed,
    )
    tmp_df = unique_md5.loc[tmp_idx]
    va_idx, te_idx = train_test_split(
        tmp_df.index,
        test_size=0.50,
        stratify=tmp_df["label"],
        random_state=seed,
    )
    md5_to_split = {}
    for idx in tr_idx:
        md5_to_split[unique_md5.loc[idx, "md5"]] = "train"
    for idx in va_idx:
        md5_to_split[unique_md5.loc[idx, "md5"]] = "val"
    for idx in te_idx:
        md5_to_split[unique_md5.loc[idx, "md5"]] = "test"

    df["split"] = df["md5"].map(md5_to_split)
    df.to_csv(processed_dir / "eurosat_splits.csv", index=False)

    class_counts = df["label"].value_counts().to_dict()
    report = {
        "source": "EuroSAT RGB (phelber/EuroSAT, Zenodo 7711810, Sentinel-2 Copernicus open data)",
        "total_images": int(len(df)),
        "num_classes": len(CLASSES),
        "invalid_corrupt_images": invalid_count,
        "unexpected_shape_or_mode_count": unexpected_shapes,
        "exact_md5_duplicates": exact_dups,
        "exact_dhash_collisions": near_dups_dhash,
        "class_distribution": class_counts,
        "split_counts": df["split"].value_counts().to_dict(),
        "geographic_split_limitation": (
            "EuroSAT RGB distributes class-sorted image patches without Sentinel-2 tile "
            "coordinates or geographic metadata; therefore, stratified MD5-grouped random "
            "splitting (70/15/15) is used rather than geographically separated holdouts."
        ),
    }
    logger.info("Validated %d EuroSAT images; splits=%s", len(df), report["split_counts"])
    return report
