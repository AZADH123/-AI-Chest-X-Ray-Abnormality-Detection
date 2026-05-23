"""
dataset/scripts/dicom_to_png.py
────────────────────────────────
Convert VinDr-CXR DICOM images to PNG format.

Usage:
    python dataset/scripts/dicom_to_png.py --input dataset/raw/vindrcxr/train --output dataset/images
"""

from __future__ import annotations
import argparse
import concurrent.futures
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from loguru import logger
from tqdm import tqdm

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
except ImportError:
    logger.error("pydicom not installed. Run: pip install pydicom pylibjpeg")
    sys.exit(1)

DEFAULT_INPUT  = PROJECT_ROOT / "dataset" / "raw" / "vindrcxr" / "train"
DEFAULT_OUTPUT = PROJECT_ROOT / "dataset" / "images"
DEFAULT_SIZE   = 1024


def convert_single(dicom_path: Path, output_dir: Path, size: int = DEFAULT_SIZE, clahe: bool = True):
    """Convert one DICOM file to PNG. Returns (success, message)."""
    try:
        ds = pydicom.dcmread(str(dicom_path))
        if not hasattr(ds, "pixel_array"):
            return False, f"No pixel data: {dicom_path.name}"

        try:
            if hasattr(ds, "VOILUTSequence") or hasattr(ds, "WindowCenter"):
                arr = apply_voi_lut(ds.pixel_array, ds)
            else:
                arr = ds.pixel_array.astype(float)
        except Exception:
            arr = ds.pixel_array.astype(float)

        # Invert MONOCHROME1
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr

        # Normalize to uint8
        lo, hi = arr.min(), arr.max()
        arr = ((arr - lo) / (hi - lo) * 255.0).astype(np.uint8) if hi > lo else np.zeros_like(arr, dtype=np.uint8)

        # CLAHE
        if clahe:
            clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            arr = clahe_obj.apply(arr)

        # Resize keeping aspect ratio
        h, w = arr.shape[:2]
        scale = size / max(h, w)
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)

        out_path = output_dir / (dicom_path.stem + ".png")
        cv2.imwrite(str(out_path), arr)
        return True, str(out_path)
    except Exception as e:
        return False, f"ERROR {dicom_path.name}: {e}"


def batch_convert(input_dir: Path, output_dir: Path, size: int, workers: int, clahe: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    files = list(input_dir.glob("*.dcm")) + list(input_dir.glob("*.dicom"))
    # VinDr-CXR files have no extension
    files += [p for p in input_dir.glob("*") if p.suffix == "" and p.is_file()]

    if not files:
        logger.warning(f"No DICOM files found in: {input_dir}")
        return

    logger.info(f"Converting {len(files)} DICOM files → {output_dir}")
    ok = fail = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(convert_single, f, output_dir, size, clahe): f for f in files}
        with tqdm(total=len(files), desc="Converting", unit="img") as bar:
            for fut in concurrent.futures.as_completed(futures):
                success, msg = fut.result()
                if success:
                    ok += 1
                else:
                    fail += 1
                    logger.warning(msg)
                bar.update(1)
                bar.set_postfix(ok=ok, fail=fail)

    logger.info(f"Done: {ok} success, {fail} failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert VinDr-CXR DICOMs to PNG")
    ap.add_argument("--input",   type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output",  type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--size",    type=int,  default=DEFAULT_SIZE)
    ap.add_argument("--workers", type=int,  default=4)
    ap.add_argument("--no-clahe", action="store_true")
    args = ap.parse_args()

    if not args.input.exists():
        logger.error(
            f"\nVinDr-CXR data not found at: {args.input}\n"
            "1. Register at https://physionet.org\n"
            "2. Request access to https://physionet.org/content/vindr-cxr/\n"
            "3. Extract dataset to: dataset/raw/vindrcxr/\n"
        )
        sys.exit(1)

    batch_convert(args.input, args.output, args.size, args.workers, not args.no_clahe)
