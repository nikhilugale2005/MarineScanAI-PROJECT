"""
train_yolo.py – Train a YOLOv8 model on the DRISHTI side-scan sonar dataset
and save the best checkpoint to the path expected by the MarineScanAI app.

Usage (from project root with .venv activated):
    python scripts/train_yolo.py

The script will:
  1. Verify the dataset and drishti.yaml exist.
  2. Train YOLOv8n for 30 epochs (matches original experiment).
  3. Copy the best.pt to the path configured in src/config.py.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

# ── make sure project root is on sys.path ──────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATASET_CONFIG_PATH,
    TRAIN_IMAGE_DIR,
    VAL_IMAGE_DIR,
    YOLO_CHECKPOINT_PATH,
)

# ── constants ──────────────────────────────────────────────────────────────
MODEL_BASE = "yolov8n.pt"          # nano – same base used in original run
EPOCHS = 30                        # matches original shipwreck_experiment
IMGSZ = 640
BATCH = 8                          # safe for most GPUs; reduce to 4 if OOM
WORKERS = 0                        # 0 = main thread (Windows-safe)
PROJECT_DIR = PROJECT_ROOT / "runs" / "detect" / "runs" / "detect"
RUN_NAME = "shipwreck_experiment"
DEVICE = "0"                       # GPU 0; set to "cpu" if no GPU available


def main() -> None:
    # ── sanity checks ───────────────────────────────────────────────────────
    if not DATASET_CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Dataset config not found: {DATASET_CONFIG_PATH}")
    if not TRAIN_IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Training images not found: {TRAIN_IMAGE_DIR}")
    if not VAL_IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Validation images not found: {VAL_IMAGE_DIR}")

    dest = YOLO_CHECKPOINT_PATH
    if dest.is_file():
        print(f"[INFO] YOLO checkpoint already exists at: {dest}")
        print("[INFO] Delete it first if you want to retrain.")
        return

    # ── import here so the script can be used without ultralytics for checks ──
    from ultralytics import YOLO

    print(f"[INFO] Training {MODEL_BASE} for {EPOCHS} epochs on DRISHTI dataset …")
    print(f"[INFO] Dataset config : {DATASET_CONFIG_PATH}")
    print(f"[INFO] Output dir     : {PROJECT_DIR / RUN_NAME}")

    model = YOLO(MODEL_BASE)
    model.train(
        data=str(DATASET_CONFIG_PATH),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        workers=WORKERS,
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=False,
        device=DEVICE,
        # Augmentation parameters tuned for sonar data
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,
        # Logging
        verbose=True,
        plots=True,
        save=True,
    )

    # ── copy best.pt to the expected location ───────────────────────────────
    trained_best = PROJECT_DIR / RUN_NAME / "weights" / "best.pt"
    if not trained_best.is_file():
        raise FileNotFoundError(
            f"Training finished but best.pt not found at: {trained_best}\n"
            "Check the Ultralytics output directory for the actual path."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        shutil.copy2(trained_best, dest)
        print(f"[INFO] Saved best checkpoint to: {dest}")
    else:
        print(f"[WARN] Destination already exists, skipping copy: {dest}")

    print("\n[DONE] YOLO training complete.")
    print(f"       Best checkpoint : {dest}")


if __name__ == "__main__":
    main()
