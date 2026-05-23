"""
backend/training/augmentation_config.py
─────────────────────────────────────────
Albumentations augmentation pipeline for chest X-ray images.

Medical image augmentation requires extreme care:
- NO horizontal or vertical flips (anatomical orientation)
- Conservative brightness/contrast only
- Mild geometric transforms
- No color jitter (grayscale images)
"""

from __future__ import annotations

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False


def get_train_transforms(img_size: int = 640):
    """
    Training augmentation pipeline for chest X-rays.
    Conservative transforms that preserve anatomical correctness.
    """
    if not ALBUMENTATIONS_AVAILABLE:
        raise ImportError("albumentations not installed. Run: pip install albumentations")

    return A.Compose(
        [
            # ── Geometry (very mild) ──────────────────────────────────────
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=5,       # ±5 degrees only
                border_mode=0,
                p=0.5,
            ),
            # ── Intensity ────────────────────────────────────────────────
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.6,
            ),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            # ── Grid distortion (very mild — simulates patient positioning) ─
            A.GridDistortion(num_steps=5, distort_limit=0.1, p=0.2),
            # ── Resize ───────────────────────────────────────────────────
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=0,
                value=0,
            ),
        ],
        bbox_params=A.BboxParams(
            format="yolo",            # normalized xywh
            label_fields=["class_labels"],
            min_area=100,             # drop tiny boxes
            min_visibility=0.3,       # drop boxes mostly outside frame
        ),
    )


def get_val_transforms(img_size: int = 640):
    """Validation/test: only resize + pad, no augmentation."""
    if not ALBUMENTATIONS_AVAILABLE:
        raise ImportError("albumentations not installed.")

    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=0,
                value=0,
            ),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
        ),
    )


def get_clahe_pipeline():
    """Standalone CLAHE pipeline for offline preprocessing."""
    if not ALBUMENTATIONS_AVAILABLE:
        raise ImportError("albumentations not installed.")

    return A.Compose([
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
    ])
