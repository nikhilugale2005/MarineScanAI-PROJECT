from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.config import AI4SHIPWRECKS_ROOT, SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH
from src.segmentation import (
    binary_mask_metrics,
    discover_image_mask_pairs,
    load_segmentation_checkpoint,
    predict_foreground_scores,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained U-Net on the original AI4Shipwrecks test split."
    )
    parser.add_argument("--dataset-root", type=Path, default=AI4SHIPWRECKS_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def _device(selection: str) -> torch.device:
    if selection == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this Python environment.")
    if selection == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(selection)


def _aggregate_metrics(metrics: list[dict[str, float | int]]) -> dict[str, float]:
    true_positive = sum(int(item["true_positive"]) for item in metrics)
    false_positive = sum(int(item["false_positive"]) for item in metrics)
    false_negative = sum(int(item["false_negative"]) for item in metrics)
    union = true_positive + false_positive + false_negative
    dice_denominator = 2 * true_positive + false_positive + false_negative
    return {
        "precision": (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 1.0
        ),
        "recall": (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 1.0
        ),
        "dice": 2 * true_positive / dice_denominator if dice_denominator else 1.0,
        "iou": true_positive / union if union else 1.0,
    }


def evaluate_test_split(
    dataset_root: Path,
    checkpoint_path: Path,
    *,
    threshold: float = 0.5,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Segmentation threshold must be finite and between 0 and 1.")
    model, metadata = load_segmentation_checkpoint(checkpoint_path, device)
    pairs = discover_image_mask_pairs(dataset_root, "test")
    if not pairs:
        raise ValueError(f"No test image/mask pairs found under {dataset_root / 'test'}.")

    results = []
    metrics = []
    empty_target_masks = 0
    for pair in pairs:
        with Image.open(pair.image_path) as image_file:
            image = image_file.convert("L")
            image_size = image.size
            tile_size = int(metadata["tile_size"])
            scores = predict_foreground_scores(
                model,
                image,
                device=device,
                tile_size=tile_size,
                overlap=min(64, tile_size // 4),
            )
        with Image.open(pair.mask_path) as mask_file:
            target = np.asarray(mask_file, dtype=np.uint8).astype(bool)
        if scores.shape != target.shape:
            raise ValueError(f"Prediction and target dimensions differ for {pair.image_path.name}.")
        if not target.any():
            empty_target_masks += 1
        item_metrics = binary_mask_metrics(scores >= threshold, target)
        metrics.append(item_metrics)
        results.append(
            {
                "image": pair.image_path.name,
                "width": image_size[0],
                "height": image_size[1],
                **item_metrics,
            }
        )
    return {
        "model": "AI4Shipwrecks binary U-Net",
        "dataset": "AI4Shipwrecks",
        "split": "test",
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_metadata": metadata,
        "threshold": threshold,
        "images_evaluated": len(results),
        "ground_truth_empty_masks": empty_target_masks,
        "ground_truth_masks_with_foreground": len(results) - empty_target_masks,
        "metrics": _aggregate_metrics(metrics),
        "mean_per_image_metrics": {
            name: float(np.mean([float(item[name]) for item in metrics]))
            for name in ("precision", "recall", "dice", "iou")
        },
        "per_image": results,
        "interpretation": (
            "Thresholded binary-mask overlap metrics on the held-out test split; "
            "not a calibrated probability or field-performance estimate."
        ),
    }


def main() -> None:
    args = parse_args()
    if args.output is not None and args.output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation results: {args.output}")
    result = evaluate_test_split(
        args.dataset_root,
        args.checkpoint,
        threshold=args.threshold,
        device=_device(args.device),
    )
    serialized = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output is None:
        print(serialized)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation results: {args.output}")
    args.output.write_text(serialized + "\n", encoding="utf-8")
    print(f"Saved evaluation: {args.output}")


if __name__ == "__main__":
    main()
