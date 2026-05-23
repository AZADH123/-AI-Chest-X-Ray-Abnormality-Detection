"""
dataset/scripts/verify_dataset.py
───────────────────────────────────
Validate the processed YOLO dataset before training.
Checks image-label pairings, bbox coordinates, and prints a class distribution summary.

Usage:
    python dataset/scripts/verify_dataset.py --dataset dataset/processed
"""

from __future__ import annotations
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
from loguru import logger
from tqdm import tqdm

DEFAULT_DATASET = PROJECT_ROOT / "dataset" / "processed"

CLASS_NAMES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Clavicle fracture", "Consolidation", "Edema", "Emphysema",
    "Enlarged PA", "ILD", "Infiltration", "Lung Opacity",
    "Lung cavity", "Lung cyst", "Mediastinal shift", "Nodule/Mass",
    "Pleural effusion", "Pleural thickening", "Pneumothorax", "Pulmonary fibrosis",
    "Rib fracture", "Other lesion", "No finding",
]


def verify_label_file(label_path: Path) -> list[str]:
    """Return list of errors in a label file. Empty = valid."""
    errors = []
    try:
        with open(label_path) as f:
            lines = [l.strip() for l in f if l.strip()]
        for i, line in enumerate(lines):
            parts = line.split()
            if len(parts) != 5:
                errors.append(f"Line {i+1}: expected 5 values, got {len(parts)}")
                continue
            cls_id = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                errors.append(f"Line {i+1}: coords out of [0,1]: {parts[1:]}")
            if cls_id < 0 or cls_id >= len(CLASS_NAMES):
                errors.append(f"Line {i+1}: invalid class_id={cls_id}")
    except Exception as e:
        errors.append(f"Could not read file: {e}")
    return errors


def verify_split(split_dir: Path) -> dict:
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    stats = {
        "total_images": 0, "missing_labels": 0, "invalid_labels": 0,
        "class_counts": Counter(), "errors": [],
    }

    if not img_dir.exists():
        logger.warning(f"Images directory not found: {img_dir}")
        return stats

    images = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    stats["total_images"] = len(images)

    for img_path in tqdm(images, desc=f"Verifying {split_dir.name}", unit="img"):
        lbl_path = lbl_dir / (img_path.stem + ".txt")

        if not lbl_path.exists():
            stats["missing_labels"] += 1
            stats["errors"].append(f"Missing label: {img_path.name}")
            continue

        errs = verify_label_file(lbl_path)
        if errs:
            stats["invalid_labels"] += 1
            for e in errs[:3]:  # cap output
                stats["errors"].append(f"{lbl_path.name}: {e}")
        else:
            with open(lbl_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        cls_id = int(line.split()[0])
                        stats["class_counts"][cls_id] += 1

    return stats


def print_report(split_name: str, stats: dict):
    print(f"\n{'─'*55}")
    print(f"  Split: {split_name.upper()}")
    print(f"{'─'*55}")
    print(f"  Total images  : {stats['total_images']}")
    print(f"  Missing labels: {stats['missing_labels']}")
    print(f"  Invalid labels: {stats['invalid_labels']}")
    print(f"  Class distribution:")
    for cls_id, count in sorted(stats["class_counts"].items()):
        name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"Unknown({cls_id})"
        bar = "█" * min(40, count // 10)
        print(f"    [{cls_id:2d}] {name:<25} {count:>6}  {bar}")
    if stats["errors"]:
        print(f"\n  ⚠ First 5 errors:")
        for e in stats["errors"][:5]:
            print(f"    - {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Verify YOLO dataset structure")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = ap.parse_args()

    if not args.dataset.exists():
        logger.error(f"Dataset not found: {args.dataset}. Run split_dataset.py first.")
        sys.exit(1)

    all_ok = True
    for split in ["train", "val", "test"]:
        split_dir = args.dataset / split
        if split_dir.exists():
            stats = verify_split(split_dir)
            print_report(split, stats)
            if stats["missing_labels"] > 0 or stats["invalid_labels"] > 0:
                all_ok = False

    print(f"\n{'─'*55}")
    print(f"  Overall: {'✅ PASS' if all_ok else '❌ ISSUES FOUND — see above'}")
    print(f"{'─'*55}\n")
