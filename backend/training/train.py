"""
backend/training/train.py
──────────────────────────
YOLOv8 training pipeline for chest X-ray abnormality detection.

Usage:
    # From project root:
    python backend/training/train.py
    python backend/training/train.py --model yolov8s.pt --epochs 150 --batch 8
    python backend/training/train.py --resume weights/last.pt
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from loguru import logger

try:
    from ultralytics import YOLO
except ImportError:
    logger.error("ultralytics not installed. Run: pip install ultralytics")
    sys.exit(1)


# ─── Defaults from config ────────────────────────────────────────────────────
CONFIG_PATH  = PROJECT_ROOT / "configs" / "config.yaml"
DATASET_YAML = PROJECT_ROOT / "configs" / "dataset.yaml"
WEIGHTS_DIR  = PROJECT_ROOT / "weights"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def check_dataset_exists(cfg: dict) -> bool:
    """Verify the processed dataset exists before training."""
    dataset_root = PROJECT_ROOT / cfg["dataset"]["root"]
    train_imgs   = dataset_root / "train" / "images"
    val_imgs     = dataset_root / "val"   / "images"

    if not train_imgs.exists() or not any(train_imgs.iterdir()):
        logger.error(
            f"\n{'─'*60}\n"
            f"  Training images not found: {train_imgs}\n\n"
            f"  Please complete dataset preparation first:\n"
            f"  1. python dataset/scripts/dicom_to_png.py\n"
            f"  2. python dataset/scripts/convert_annotations.py\n"
            f"  3. python dataset/scripts/split_dataset.py\n"
            f"{'─'*60}\n"
        )
        return False

    n_train = len(list(train_imgs.glob("*")))
    n_val   = len(list(val_imgs.glob("*"))) if val_imgs.exists() else 0
    logger.info(f"Dataset ready → Train: {n_train} | Val: {n_val} images")
    return True


def train(
    model_name: str   = "yolov8n.pt",
    epochs: int       = 100,
    batch: int        = 16,
    img_size: int     = 640,
    device: str       = "auto",
    patience: int     = 15,
    workers: int      = 4,
    resume: str | None = None,
    name: str         = "chest_xray_v1",
) -> Path:
    """
    Run YOLOv8 training and return the path to best weights.

    Args:
        model_name : Pretrained model (yolov8n.pt) or .pt weights to resume from.
        epochs     : Max training epochs.
        batch      : Batch size (-1 for auto-batch).
        img_size   : Training image size.
        device     : 'auto', 'cpu', or GPU index '0'.
        patience   : Early stopping patience (epochs without improvement).
        workers    : DataLoader workers.
        resume     : Path to weights to resume training from.
        name       : Experiment name (used for output subdirectory).

    Returns:
        Path to best.pt weights file.
    """
    cfg = load_config()

    # ── Check dataset ─────────────────────────────────────────────────────
    if not check_dataset_exists(cfg):
        sys.exit(1)

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Resolve dataset YAML absolute path ────────────────────────────────
    dataset_yaml_abs = str(DATASET_YAML.resolve())

    # Patch dataset.yaml to use absolute paths (required on Windows)
    with open(DATASET_YAML) as f:
        ds_cfg = yaml.safe_load(f)

    ds_cfg["path"] = str((PROJECT_ROOT / cfg["dataset"]["root"]).resolve())

    patched_yaml = PROJECT_ROOT / "configs" / "dataset_abs.yaml"
    with open(patched_yaml, "w") as f:
        yaml.dump(ds_cfg, f, default_flow_style=False)

    # ── Load model ────────────────────────────────────────────────────────
    if resume:
        logger.info(f"Resuming training from: {resume}")
        model = YOLO(resume)
    else:
        logger.info(f"Starting training with base model: {model_name}")
        model = YOLO(model_name)

    logger.info(
        f"Training config:\n"
        f"  Dataset : {patched_yaml}\n"
        f"  Epochs  : {epochs}\n"
        f"  Batch   : {batch}\n"
        f"  ImgSize : {img_size}\n"
        f"  Device  : {device}\n"
        f"  Patience: {patience}\n"
    )

    # ── Train ─────────────────────────────────────────────────────────────
    results = model.train(
        data       = str(patched_yaml),
        epochs     = epochs,
        batch      = batch,
        imgsz      = img_size,
        device     = device,
        patience   = patience,
        workers    = workers,
        project    = str(PROJECT_ROOT / "outputs" / "training"),
        name       = name,
        save       = True,
        save_period= cfg["training"].get("save_period", 10),
        # Conservative augmentation (overrides ultralytics defaults for medical images)
        hsv_h      = 0.0,
        hsv_s      = 0.0,
        hsv_v      = cfg["training"]["augment"]["hsv_v"],
        degrees    = cfg["training"]["augment"]["degrees"],
        translate  = cfg["training"]["augment"]["translate"],
        scale      = cfg["training"]["augment"]["scale"],
        flipud     = 0.0,
        fliplr     = 0.0,
        mosaic     = cfg["training"]["augment"]["mosaic"],
        mixup      = 0.0,
        # Logging
        plots      = True,
        verbose    = True,
    )

    # ── Copy best weights to weights/ ─────────────────────────────────────
    training_dir = PROJECT_ROOT / "outputs" / "training" / name
    best_pt = training_dir / "weights" / "best.pt"
    last_pt = training_dir / "weights" / "last.pt"

    dest_best = WEIGHTS_DIR / "best.pt"
    dest_last = WEIGHTS_DIR / "last.pt"

    if best_pt.exists():
        import shutil
        shutil.copy2(best_pt, dest_best)
        shutil.copy2(last_pt, dest_last)
        logger.info(f"✅ Training complete. Best weights → {dest_best}")
    else:
        logger.warning("best.pt not found in training output directory.")

    return dest_best


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train YOLOv8 on VinDr-CXR chest X-rays")
    ap.add_argument("--model",   type=str, default="yolov8n.pt", help="Base model or resume .pt")
    ap.add_argument("--epochs",  type=int, default=100)
    ap.add_argument("--batch",   type=int, default=16)
    ap.add_argument("--imgsz",   type=int, default=640)
    ap.add_argument("--device",  type=str, default="auto")
    ap.add_argument("--patience",type=int, default=15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume",  type=str, default=None, help="Resume from .pt checkpoint")
    ap.add_argument("--name",    type=str, default="chest_xray_v1")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        model_name = args.model,
        epochs     = args.epochs,
        batch      = args.batch,
        img_size   = args.imgsz,
        device     = args.device,
        patience   = args.patience,
        workers    = args.workers,
        resume     = args.resume,
        name       = args.name,
    )
