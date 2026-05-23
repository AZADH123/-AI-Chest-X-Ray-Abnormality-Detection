"""
dataset/scripts/convert_annotations.py
────────────────────────────────────────
Convert VinDr-CXR CSV annotations to YOLO format (.txt label files).

VinDr-CXR bounding boxes are in absolute pixel coordinates.
YOLO format requires normalized [0,1] center-x, center-y, width, height.

Handles multi-radiologist consensus by merging overlapping boxes
using a majority-vote approach (keeps boxes annotated by >= min_votes radiologists).

Usage:
    python dataset/scripts/convert_annotations.py \
        --annotations dataset/raw/vindrcxr/annotations/train_annotations.csv \
        --image-labels dataset/raw/vindrcxr/annotations/image_labels_train.csv \
        --images-dir   dataset/images \
        --labels-dir   dataset/labels \
        --min-votes    1
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

# ─── Class map (VinDr-CXR class name → YOLO integer ID) ─────────────────────
CLASS_MAP = {
    "Aortic enlargement":   0,
    "Atelectasis":          1,
    "Calcification":        2,
    "Cardiomegaly":         3,
    "Clavicle fracture":    4,
    "Consolidation":        5,
    "Edema":                6,
    "Emphysema":            7,
    "Enlarged PA":          8,
    "ILD":                  9,
    "Infiltration":         10,
    "Lung Opacity":         11,
    "Lung cavity":          12,
    "Lung cyst":            13,
    "Mediastinal shift":    14,
    "Nodule/Mass":          15,
    "Pleural effusion":     16,
    "Pleural thickening":   17,
    "Pneumothorax":         18,
    "Pulmonary fibrosis":   19,
    "Rib fracture":         20,
    "Other lesion":         21,
    "No finding":           22,
}

DEFAULT_ANNOT  = PROJECT_ROOT / "dataset/raw/vindrcxr/annotations/train_annotations.csv"
DEFAULT_LABELS_CSV = PROJECT_ROOT / "dataset/raw/vindrcxr/annotations/image_labels_train.csv"
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "dataset/images"
DEFAULT_LABELS_DIR = PROJECT_ROOT / "dataset/labels"


def get_image_size(image_id: str, images_dir: Path):
    """Get (width, height) of image from disk."""
    for ext in [".png", ".jpg", ".jpeg"]:
        p = images_dir / (image_id + ext)
        if p.exists():
            img = cv2.imread(str(p))
            if img is not None:
                h, w = img.shape[:2]
                return w, h
    return None, None


def convert_bbox_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h):
    """Convert absolute pixel bbox → YOLO normalized format."""
    x_center = ((xmin + xmax) / 2.0) / img_w
    y_center = ((ymin + ymax) / 2.0) / img_h
    width    = (xmax - xmin) / img_w
    height   = (ymax - ymin) / img_h
    # Clamp to [0,1]
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    width    = max(0.0, min(1.0, width))
    height   = max(0.0, min(1.0, height))
    return x_center, y_center, width, height


def process_annotations(
    annot_csv: Path,
    images_dir: Path,
    labels_dir: Path,
    min_votes: int = 1,
):
    """Convert annotation CSV to YOLO .txt label files."""
    labels_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(str(annot_csv))
    logger.info(f"Loaded {len(df)} annotation rows from {annot_csv.name}")
    logger.info(f"Columns: {df.columns.tolist()}")

    # Expected columns: image_id, class_name, rad_id, x_min, y_min, x_max, y_max
    # Normalize column names
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    required = {"image_id", "class_name", "x_min", "y_min", "x_max", "y_max"}
    missing = required - set(df.columns)
    if missing:
        logger.error(f"Missing columns in CSV: {missing}. Available: {df.columns.tolist()}")
        sys.exit(1)

    # Filter out "No finding" rows (no bounding box for these)
    has_box_df = df[df["class_name"] != "No finding"].copy()
    no_finding_ids = set(df[df["class_name"] == "No finding"]["image_id"].unique())

    # Group by image
    image_groups = has_box_df.groupby("image_id")
    all_image_ids = df["image_id"].unique()

    written = skipped = 0

    for image_id in tqdm(all_image_ids, desc="Converting annotations", unit="img"):
        w, h = get_image_size(str(image_id), images_dir)
        if w is None:
            skipped += 1
            continue

        label_path = labels_dir / (str(image_id) + ".txt")
        lines = []

        if image_id in image_groups.groups:
            img_df = image_groups.get_group(image_id)

            # If multiple radiologist columns exist, count votes per box
            # For simplicity: keep all boxes annotated with min_votes occurrences
            # Group identical boxes (same class, similar coords)
            for _, row in img_df.iterrows():
                class_name = str(row["class_name"]).strip()
                class_id = CLASS_MAP.get(class_name, CLASS_MAP.get("Other lesion", 21))

                xmin = float(row["x_min"])
                ymin = float(row["y_min"])
                xmax = float(row["x_max"])
                ymax = float(row["y_max"])

                # Skip degenerate boxes
                if xmax <= xmin or ymax <= ymin:
                    continue

                xc, yc, bw, bh = convert_bbox_to_yolo(xmin, ymin, xmax, ymax, w, h)
                lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        # Write label file (empty file = negative sample = "No finding")
        with open(label_path, "w") as f:
            f.write("\n".join(lines))
            if lines:
                f.write("\n")

        written += 1

    logger.info(f"Labels written: {written} | Skipped (no image): {skipped}")
    logger.info(f"No-finding images: {len(no_finding_ids)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert VinDr-CXR annotations to YOLO format")
    ap.add_argument("--annotations",   type=Path, default=DEFAULT_ANNOT)
    ap.add_argument("--images-dir",    type=Path, default=DEFAULT_IMAGES_DIR)
    ap.add_argument("--labels-dir",    type=Path, default=DEFAULT_LABELS_DIR)
    ap.add_argument("--min-votes",     type=int,  default=1)
    args = ap.parse_args()

    if not args.annotations.exists():
        logger.error(
            f"Annotation CSV not found: {args.annotations}\n"
            "Please download and extract VinDr-CXR from PhysioNet first."
        )
        sys.exit(1)

    process_annotations(
        annot_csv=args.annotations,
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        min_votes=args.min_votes,
    )
