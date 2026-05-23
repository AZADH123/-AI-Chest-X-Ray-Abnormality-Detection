"""
dataset/scripts/split_dataset.py
──────────────────────────────────
Stratified train/val/test split for the YOLO dataset.

Copies images and matching label files into:
    dataset/processed/train/images  + train/labels
    dataset/processed/val/images    + val/labels
    dataset/processed/test/images   + test/labels

Usage:
    python dataset/scripts/split_dataset.py \
        --images dataset/images \
        --labels dataset/labels \
        --output dataset/processed \
        --train 0.70 --val 0.20 --test 0.10
"""

from __future__ import annotations
import argparse
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from loguru import logger
from tqdm import tqdm

DEFAULT_IMAGES = PROJECT_ROOT / "dataset" / "images"
DEFAULT_LABELS = PROJECT_ROOT / "dataset" / "labels"
DEFAULT_OUTPUT = PROJECT_ROOT / "dataset" / "processed"


def get_primary_class(label_path: Path) -> int:
    """Return the most common class ID in a label file (for stratification)."""
    try:
        with open(label_path) as f:
            lines = [l.strip() for l in f if l.strip()]
        if not lines:
            return -1  # negative sample
        classes = [int(line.split()[0]) for line in lines]
        return Counter(classes).most_common(1)[0][0]
    except Exception:
        return -1


def split_dataset(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float   = 0.20,
    test_ratio: float  = 0.10,
    seed: int = 42,
):
    random.seed(seed)

    # ── Collect paired samples ─────────────────────────────────────────────
    image_exts = {".png", ".jpg", ".jpeg"}
    images = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in image_exts])

    paired = []
    for img_path in images:
        lbl_path = labels_dir / (img_path.stem + ".txt")
        if lbl_path.exists():
            paired.append((img_path, lbl_path))
        else:
            logger.warning(f"No label for: {img_path.name} — skipping")

    logger.info(f"Total paired samples: {len(paired)}")

    # ── Stratified split by primary class ─────────────────────────────────
    by_class: dict[int, list] = {}
    for pair in paired:
        cls = get_primary_class(pair[1])
        by_class.setdefault(cls, []).append(pair)

    train_pairs, val_pairs, test_pairs = [], [], []

    for cls_id, pairs in by_class.items():
        random.shuffle(pairs)
        n = len(pairs)
        n_train = max(1, int(n * train_ratio))
        n_val   = max(1, int(n * val_ratio))
        # Rest goes to test
        train_pairs.extend(pairs[:n_train])
        val_pairs.extend(pairs[n_train:n_train + n_val])
        test_pairs.extend(pairs[n_train + n_val:])

    logger.info(f"Split → Train: {len(train_pairs)} | Val: {len(val_pairs)} | Test: {len(test_pairs)}")

    # ── Copy files ─────────────────────────────────────────────────────────
    splits = {
        "train": train_pairs,
        "val":   val_pairs,
        "test":  test_pairs,
    }

    for split_name, pairs in splits.items():
        img_out = output_dir / split_name / "images"
        lbl_out = output_dir / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path, lbl_path in tqdm(pairs, desc=f"Copying {split_name}", unit="img"):
            shutil.copy2(img_path, img_out / img_path.name)
            shutil.copy2(lbl_path, lbl_out / lbl_path.name)

    logger.info(f"Dataset split complete → {output_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Split YOLO dataset into train/val/test")
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--train",  type=float, default=0.70)
    ap.add_argument("--val",    type=float, default=0.20)
    ap.add_argument("--test",   type=float, default=0.10)
    ap.add_argument("--seed",   type=int,   default=42)
    args = ap.parse_args()

    if not args.images.exists():
        logger.error(f"Images directory not found: {args.images}. Run dicom_to_png.py first.")
        sys.exit(1)

    split_dataset(args.images, args.labels, args.output, args.train, args.val, args.test, args.seed)
