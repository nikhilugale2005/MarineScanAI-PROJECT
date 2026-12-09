"""Train and evaluate the SeaClear underwater camera YOLOv8n detector."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from src.camera_data import DERIVED_SEACLEAR_YOLO_ROOT, prepare_seaclear_yolo_dataset
from src.config import EVALUATIONS_ROOT, ROOT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8n on SeaClear camera splits.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "models" / "seaclear_camera_yolo.pt",
    )
    parser.add_argument(
        "--eval-output",
        type=Path,
        default=EVALUATIONS_ROOT / "camera_yolo_eval.json",
    )
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {args.output}")
    if args.eval_output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation JSON: {args.eval_output}")

    yaml_path = prepare_seaclear_yolo_dataset(DERIVED_SEACLEAR_YOLO_ROOT)
    base_weights = ROOT_DIR / "yolov8n.pt"
    model = YOLO(str(base_weights if base_weights.is_file() else "yolov8n.pt"))
    device = 0 if torch.cuda.is_available() else "cpu"

    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        device=device,
        project=str(ROOT_DIR / "runs" / "detect"),
        name="seaclear_camera_yolo",
        exist_ok=True,
        verbose=True,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected trained weights missing: {best_pt}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, args.output)

    trained = YOLO(str(args.output))
    val_metrics = trained.val(data=str(yaml_path), split="val", imgsz=args.imgsz, batch=4, workers=0, device=device)
    test_metrics = trained.val(data=str(yaml_path), split="test", imgsz=args.imgsz, batch=4, workers=0, device=device)

    payload = {
        "model": "YOLOv8n (SeaClear camera 40-class detector)",
        "dataset_yaml": str(yaml_path),
        "epochs": args.epochs,
        "checkpoint": str(args.output),
        "val_metrics_lokrum_jakljan": {
            "precision": float(val_metrics.box.mp),
            "recall": float(val_metrics.box.mr),
            "map50": float(val_metrics.box.map50),
            "map50_95": float(val_metrics.box.map),
        },
        "test_metrics_marseille": {
            "precision": float(test_metrics.box.mp),
            "recall": float(test_metrics.box.mr),
            "map50": float(test_metrics.box.map50),
            "map50_95": float(test_metrics.box.map),
        },
    }
    args.eval_output.parent.mkdir(parents=True, exist_ok=True)
    args.eval_output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved camera YOLO checkpoint: {args.output} | eval: {args.eval_output}")


if __name__ == "__main__":
    main()
