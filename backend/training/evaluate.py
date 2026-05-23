"""
backend/training/evaluate.py
──────────────────────────────
Evaluate trained YOLOv8 model on the test split.
Calculates and logs mAP, precision, recall, F1 per class.
Generates confusion matrix and saves all metrics to outputs/metrics/.

Usage:
    python backend/training/evaluate.py
    python backend/training/evaluate.py --weights weights/best.pt --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from loguru import logger

try:
    from ultralytics import YOLO
except ImportError:
    logger.error("ultralytics not installed.")
    sys.exit(1)


CLASS_NAMES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Clavicle fracture", "Consolidation", "Edema", "Emphysema",
    "Enlarged PA", "ILD", "Infiltration", "Lung Opacity",
    "Lung cavity", "Lung cyst", "Mediastinal shift", "Nodule/Mass",
    "Pleural effusion", "Pleural thickening", "Pneumothorax", "Pulmonary fibrosis",
    "Rib fracture", "Other lesion", "No finding",
]

METRICS_DIR  = PROJECT_ROOT / "outputs" / "metrics"
WEIGHTS_PATH = PROJECT_ROOT / "weights" / "best.pt"
DATASET_YAML = PROJECT_ROOT / "configs" / "dataset_abs.yaml"


def evaluate(
    weights: str | Path = WEIGHTS_PATH,
    split: str = "test",
    img_size: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
    device: str = "auto",
) -> dict:
    """
    Run model evaluation and return a metrics dictionary.

    Returns:
        dict with keys: mAP50, mAP50_95, precision, recall, per_class
    """
    weights = Path(weights)
    if not weights.exists():
        logger.error(
            f"Weights not found: {weights}\n"
            "Train the model first with: python backend/training/train.py"
        )
        return {}

    if not DATASET_YAML.exists():
        # Fall back to original dataset.yaml and patch it
        src_yaml = PROJECT_ROOT / "configs" / "dataset.yaml"
        with open(src_yaml) as f:
            ds_cfg = yaml.safe_load(f)
        ds_cfg["path"] = str((PROJECT_ROOT / "dataset" / "processed").resolve())
        with open(DATASET_YAML, "w") as f:
            yaml.dump(ds_cfg, f)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info(f"Evaluating model: {weights} on [{split}] split...")
    model = YOLO(str(weights))

    results = model.val(
        data    = str(DATASET_YAML),
        split   = split,
        imgsz   = img_size,
        conf    = conf,
        iou     = iou,
        device  = device,
        plots   = True,
        save_json = True,
        project = str(METRICS_DIR),
        name    = f"eval_{split}",
        verbose = True,
    )

    # ── Extract metrics ───────────────────────────────────────────────────
    metrics_dict = {
        "mAP50":     float(results.box.map50),
        "mAP50_95":  float(results.box.map),
        "precision":  float(results.box.mp),
        "recall":     float(results.box.mr),
        "per_class": {},
    }

    # Per-class precision, recall, AP50
    if hasattr(results.box, "ap_class_index") and results.box.ap_class_index is not None:
        for idx, class_id in enumerate(results.box.ap_class_index):
            class_name = CLASS_NAMES[int(class_id)] if int(class_id) < len(CLASS_NAMES) else str(class_id)
            metrics_dict["per_class"][class_name] = {
                "precision": float(results.box.p[idx]) if results.box.p is not None else 0.0,
                "recall":    float(results.box.r[idx]) if results.box.r is not None else 0.0,
                "AP50":      float(results.box.ap50[idx]) if results.box.ap50 is not None else 0.0,
            }

    # ── Save to JSON ──────────────────────────────────────────────────────
    out_json = METRICS_DIR / f"metrics_{split}.json"
    with open(out_json, "w") as f:
        json.dump(metrics_dict, f, indent=2)

    logger.info(f"Metrics saved to: {out_json}")

    # ── Print summary ─────────────────────────────────────────────────────
    print(f"\n{'═'*50}")
    print(f"  Evaluation Results ({split.upper()} split)")
    print(f"{'═'*50}")
    print(f"  mAP@0.5      : {metrics_dict['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95 : {metrics_dict['mAP50_95']:.4f}")
    print(f"  Precision    : {metrics_dict['precision']:.4f}")
    print(f"  Recall       : {metrics_dict['recall']:.4f}")
    if metrics_dict["per_class"]:
        print(f"\n  Per-class AP@0.5:")
        for cls_name, m in metrics_dict["per_class"].items():
            print(f"    {cls_name:<28} AP50={m['AP50']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}")
    print(f"{'═'*50}\n")

    return metrics_dict


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate YOLOv8 chest X-ray model")
    ap.add_argument("--weights", type=str, default=str(WEIGHTS_PATH))
    ap.add_argument("--split",   type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--imgsz",   type=int, default=640)
    ap.add_argument("--conf",    type=float, default=0.25)
    ap.add_argument("--iou",     type=float, default=0.45)
    ap.add_argument("--device",  type=str, default="auto")
    args = ap.parse_args()

    evaluate(args.weights, args.split, args.imgsz, args.conf, args.iou, args.device)
