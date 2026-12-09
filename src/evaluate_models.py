from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

from src.config import (
    ANOMALY_THRESHOLD_PATH,
    AUTOENCODER_CHECKPOINT_PATH,
    DATASET_CONFIG_PATH,
    DEFAULT_YOLO_CONFIDENCE,
    EVALUATIONS_ROOT,
    ROOT_DIR,
    TEST_IMAGE_DIR,
    TEST_LABEL_DIR,
    VAL_IMAGE_DIR,
    YOLO_CHECKPOINT_PATH,
    YOLO_FALLBACK_CHECKPOINT_PATH,
    YOLO_IMAGE_SIZE,
    YOLO_EVALUATION_BATCH_SIZE,
    YOLO_METRIC_CONFIDENCE,
    YOLO_METRIC_NMS_IOU,
    YOLO_NMS_IOU,
)
from src.inference import (
    first_existing,
    load_autoencoder_model,
    load_threshold,
    preprocess_autoencoder_image,
)
from ui.theme import BRAND_COLORS, ERROR_CMAP
from ultralytics import YOLO

ROOT = ROOT_DIR
YOLO_CANDIDATES = [YOLO_CHECKPOINT_PATH, YOLO_FALLBACK_CHECKPOINT_PATH]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _box_iou(box_a: list[float] | tuple[float, ...], box_b: list[float] | tuple[float, ...]) -> float:
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def save_per_class_plot(class_metrics: list[dict], output_path: Path) -> None:
    measured = [row for row in class_metrics if row["map50"] is not None]
    labels = [row["class_name"] for row in measured]
    map50 = [row["map50"] for row in measured]
    map50_95 = [row["map50_95"] for row in measured]
    positions = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    axis.bar(
        positions - 0.18,
        map50,
        width=0.36,
        label="mAP@50",
        color=BRAND_COLORS["primary"],
    )
    axis.bar(
        positions + 0.18,
        map50_95,
        width=0.36,
        label="mAP@50-95",
        color=BRAND_COLORS["sepia"],
    )
    axis.set_xticks(positions, labels, rotation=15, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Average precision")
    axis.set_title("Per-class detection performance")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def compare_nms_settings(output_dir: Path, sample_size: int = 23) -> dict:
    image_paths = sorted(TEST_IMAGE_DIR.glob("wreckR_ship-*.jpg"))[:sample_size]
    if len(image_paths) != sample_size:
        raise RuntimeError(f"Expected {sample_size} shipwreck images for NMS comparison; found {len(image_paths)}.")
    checkpoint = first_existing(YOLO_CANDIDATES)
    if checkpoint is None:
        raise FileNotFoundError("YOLO checkpoint not found in the expected project locations.")
    model = YOLO(str(checkpoint))

    settings = {
        YOLO_METRIC_NMS_IOU: {"detections": 0, "ground_truth_matches": 0, "duplicate_ground_truth_hits": 0},
        YOLO_NMS_IOU: {"detections": 0, "ground_truth_matches": 0, "duplicate_ground_truth_hits": 0},
    }
    per_image = []
    for image_path in image_paths:
        label_path = TEST_LABEL_DIR / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing test label: {label_path}")
        with Image.open(image_path) as image:
            width, height = image.size
        ground_truth = []
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"Invalid YOLO label at {label_path}:{line_number}")
            class_id, center_x, center_y, box_width, box_height = map(float, fields)
            ground_truth.append(
                (
                    int(class_id),
                    (
                        (center_x - box_width / 2) * width,
                        (center_y - box_height / 2) * height,
                        (center_x + box_width / 2) * width,
                        (center_y + box_height / 2) * height,
                    ),
                )
            )

        image_result = {"image": image_path.name}
        for nms_iou in (YOLO_METRIC_NMS_IOU, YOLO_NMS_IOU):
            prediction = model.predict(
                str(image_path),
                imgsz=YOLO_IMAGE_SIZE,
                conf=DEFAULT_YOLO_CONFIDENCE,
                iou=nms_iou,
                verbose=False,
            )[0]
            boxes = prediction.boxes
            detections = (
                []
                if boxes is None
                else [
                    (int(class_id), tuple(box))
                    for class_id, box in zip(boxes.cls.int().cpu().tolist(), boxes.xyxy.cpu().tolist())
                ]
            )
            matches_per_truth = []
            for true_class, true_box in ground_truth:
                candidates = sum(
                    1
                    for predicted_class, predicted_box in detections
                    if predicted_class == true_class and _box_iou(predicted_box, true_box) >= 0.5
                )
                matches_per_truth.append(candidates)
            summary = settings[nms_iou]
            summary["detections"] += len(detections)
            summary["ground_truth_matches"] += sum(count > 0 for count in matches_per_truth)
            summary["duplicate_ground_truth_hits"] += sum(max(0, count - 1) for count in matches_per_truth)
            image_result[str(nms_iou)] = {
                "detections": len(detections),
                "ground_truth_matches_iou_0_5": sum(count > 0 for count in matches_per_truth),
                "duplicate_ground_truth_hits": sum(max(0, count - 1) for count in matches_per_truth),
            }
        per_image.append(image_result)

    report = {
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "sample_images": sample_size,
        "confidence": DEFAULT_YOLO_CONFIDENCE,
        "ground_truth_match_iou": 0.5,
        "settings": {str(key): value for key, value in settings.items()},
        "per_image": per_image,
        "scope_note": "Targeted shipwreck-only subset diagnostic; not a full-dataset NMS optimization.",
    }
    output_path = output_dir / "nms_iou_comparison.json"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing NMS comparison: {output_path}")
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_yolo(split: str, output_dir: Path) -> dict:
    checkpoint = first_existing(YOLO_CANDIDATES)
    if checkpoint is None:
        raise FileNotFoundError("YOLO checkpoint not found in the expected project locations.")
    data_path = DATASET_CONFIG_PATH
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {data_path}")

    yolo_output = output_dir / "yolo"
    yolo_output.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(checkpoint))
    metrics = model.val(
        data=str(data_path),
        split=split,
        imgsz=YOLO_IMAGE_SIZE,
        batch=YOLO_EVALUATION_BATCH_SIZE,
        workers=0,
        conf=YOLO_METRIC_CONFIDENCE,
        iou=YOLO_NMS_IOU,
        plots=True,
        save_json=False,
        project=str(yolo_output),
        name="test_split",
        exist_ok=False,
        verbose=False,
    )

    metric_values = metrics.results_dict
    aggregate = {
        "precision": float(metric_values["metrics/precision(B)"]),
        "recall": float(metric_values["metrics/recall(B)"]),
        "map50": float(metric_values["metrics/mAP50(B)"]),
        "map50_95": float(metric_values["metrics/mAP50-95(B)"]),
    }

    per_class = {
        row["Class"]: row
        for row in metrics.summary(normalize=True, decimals=8)
    }
    names = metrics.names
    class_metrics = []
    for class_id, class_name in names.items():
        measured = per_class.get(class_name)
        class_metrics.append(
            {
                "class_id": int(class_id),
                "class_name": class_name,
                "instances": int(measured["Instances"]) if measured else 0,
                "precision": measured["Box-P"] if measured else None,
                "recall": measured["Box-R"] if measured else None,
                "map50": measured["mAP50"] if measured else None,
                "map50_95": measured["mAP50-95"] if measured else None,
            }
        )

    confusion = metrics.confusion_matrix
    matrix = np.asarray(confusion.matrix, dtype=np.int64)
    class_names = [names[index] for index in range(len(names))]
    matrix_labels = class_names + ["background"]
    matrix_path = output_dir / "confusion_matrix.csv"
    with matrix_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["predicted \\ true", *matrix_labels])
        for label, row in zip(matrix_labels, matrix):
            writer.writerow([label, *row.tolist()])

    matrix_plot_path = Path(metrics.save_dir) / "confusion_matrix.png"
    if matrix_plot_path.is_file():
        from shutil import copy2

        copy2(matrix_plot_path, output_dir / "confusion_matrix.png")

    # Ultralytics confusion matrix rows are predicted classes and columns are true classes.
    false_positives = matrix[:-1, -1]
    false_negatives = matrix[-1, :-1]
    per_class_errors = [
        {
            "class_name": class_names[index],
            "false_positives": int(false_positives[index]),
            "false_negatives": int(false_negatives[index]),
        }
        for index in range(len(class_names))
    ]

    report = {
        "evaluation": "Ultralytics validation on the configured test split",
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": _sha256(checkpoint),
        "dataset_config": str(data_path.relative_to(ROOT)),
        "split": split,
        "device": str(DEVICE),
        "configuration": {
            "imgsz": YOLO_IMAGE_SIZE,
            "batch": YOLO_EVALUATION_BATCH_SIZE,
            "workers": 0,
            "confidence_for_metric_curve": YOLO_METRIC_CONFIDENCE,
            "nms_iou_for_metric_curve": YOLO_NMS_IOU,
            "plots": True,
        },
        "aggregate": aggregate,
        "per_class": class_metrics,
        "confusion_matrix_labels": matrix_labels,
        "confusion_matrix": matrix.tolist(),
        "false_positive_false_negative_counts_from_confusion_matrix": per_class_errors,
        "confusion_matrix_orientation": "rows=predicted class, columns=true class; last row/column=background",
    }
    (output_dir / "yolo_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["class_id", "class_name", "instances", "precision", "recall", "map50", "map50_95"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(class_metrics)
    save_per_class_plot(class_metrics, output_dir / "per_class_performance.png")
    return report


def evaluate_autoencoder(output_dir: Path, limit: int | None = None) -> dict:
    if not VAL_IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Validation image directory not found: {VAL_IMAGE_DIR}")
    model = load_autoencoder_model(AUTOENCODER_CHECKPOINT_PATH, DEVICE)
    threshold = load_threshold(ANOMALY_THRESHOLD_PATH)
    image_paths = sorted(
        path
        for extension in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
        for path in VAL_IMAGE_DIR.glob(extension)
    )
    if limit is not None:
        image_paths = image_paths[:limit]
    if not image_paths:
        raise RuntimeError(f"No images found in {VAL_IMAGE_DIR}")

    per_image = []
    with torch.inference_mode():
        for path in image_paths:
            with Image.open(path) as image:
                tensor = preprocess_autoencoder_image(image).unsqueeze(0).to(DEVICE)
            reconstruction = model(tensor)
            per_image.append((path, float(F.mse_loss(reconstruction, tensor).item())))

    errors = np.asarray([score for _, score in per_image], dtype=np.float64)
    sample_dir = output_dir / "autoencoder_samples"
    sample_dir.mkdir(parents=True, exist_ok=False)
    sorted_samples = sorted(per_image, key=lambda entry: entry[1])
    sample_records = []
    for category, samples in (
        ("low_error", sorted_samples[:3]),
        ("high_error", sorted_samples[-3:][::-1]),
    ):
        for index, (path, mse) in enumerate(samples, start=1):
            with Image.open(path) as image:
                tensor = preprocess_autoencoder_image(image).unsqueeze(0).to(DEVICE)
            with torch.inference_mode():
                reconstruction = model(tensor)
            original_array = tensor[0, 0].cpu().numpy()
            reconstruction_array = reconstruction[0, 0].cpu().numpy()
            error_map = np.abs(original_array - reconstruction_array)

            figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
            axes[0].imshow(original_array, cmap="gray", vmin=0, vmax=1)
            axes[0].set_title("Original")
            axes[1].imshow(reconstruction_array, cmap="gray", vmin=0, vmax=1)
            axes[1].set_title("Reconstruction")
            heatmap = axes[2].imshow(
                error_map,
                cmap=ERROR_CMAP,
                vmin=0,
                vmax=max(float(error_map.max()), 1e-6),
            )
            axes[2].set_title("Absolute error")
            figure.colorbar(heatmap, ax=axes[2], label="Absolute pixel error")
            for axis in axes:
                axis.axis("off")
            figure.suptitle(f"{category.replace('_', ' ').title()} | {path.name} | MSE={mse:.8f}")
            figure.savefig(sample_dir / f"{category}_{index}_{path.stem}.png", dpi=140)
            plt.close(figure)
            sample_records.append({"category": category, "image": path.name, "mse": mse})

    with (output_dir / "autoencoder_per_image.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "mse", "above_provisional_threshold"])
        writer.writerows((path.name, score, score > threshold) for path, score in per_image)

    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    axis.hist(
        errors,
        bins=40,
        color=BRAND_COLORS["primary"],
        edgecolor=BRAND_COLORS["surface"],
        alpha=0.9,
    )
    axis.axvline(
        threshold,
        color=BRAND_COLORS["burnt_sienna"],
        linestyle="--",
        linewidth=2,
        label=f"Provisional threshold {threshold:.6f}",
    )
    axis.set(title="Validation reconstruction-error distribution", xlabel="Per-image MSE", ylabel="Image count")
    axis.legend()
    figure.savefig(output_dir / "autoencoder_error_distribution.png", dpi=150)
    plt.close(figure)

    report = {
        "split": "val",
        "images_evaluated": len(errors),
        "device": str(DEVICE),
        "checkpoint": str(AUTOENCODER_CHECKPOINT_PATH.relative_to(ROOT_DIR)),
        "checkpoint_sha256": _sha256(AUTOENCODER_CHECKPOINT_PATH),
        "threshold_checkpoint_sha256": _sha256(AUTOENCODER_CHECKPOINT_PATH),
        "threshold": threshold,
        "threshold_type": "provisional_95th_percentile",
        "mean_mse": float(np.mean(errors)),
        "median_mse": float(np.median(errors)),
        "std_mse": float(np.std(errors)),
        "min_mse": float(np.min(errors)),
        "p95_mse": float(np.percentile(errors, 95)),
        "p99_mse": float(np.percentile(errors, 99)),
        "max_mse": float(np.max(errors)),
        "images_above_threshold": int(np.sum(errors > threshold)),
        "images_at_or_below_threshold": int(np.sum(errors <= threshold)),
        "ground_truth_anomaly_labels_available": False,
        "samples": sample_records,
        "interpretation": "Reconstruction error is a review signal, not a debris probability or confirmed anomaly classification.",
    }
    (output_dir / "autoencoder_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the existing MarineScanAI checkpoints without training.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--limit-autoencoder", type=int, default=None, help="Optional limit; omit to evaluate all validation images.")
    parser.add_argument("--skip-yolo", action="store_true")
    parser.add_argument("--skip-autoencoder", action="store_true")
    parser.add_argument("--nms-comparison-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None, help="New output directory; an existing directory is never overwritten.")
    args = parser.parse_args()
    if args.nms_comparison_only:
        if args.output_dir is None or not args.output_dir.is_dir():
            parser.error("--nms-comparison-only requires an existing --output-dir.")
        print(json.dumps(compare_nms_settings(args.output_dir), indent=2))
        return
    if args.skip_yolo and args.skip_autoencoder:
        parser.error("At least one evaluation must be selected.")
    if args.limit_autoencoder is not None and args.limit_autoencoder <= 0:
        parser.error("--limit-autoencoder must be positive.")

    output_dir = (
        args.output_dir
        or EVALUATIONS_ROOT / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Output directory: {output_dir.relative_to(ROOT) if output_dir.is_relative_to(ROOT) else output_dir}")
    if not args.skip_yolo:
        print("Running YOLO evaluation on the configured split...")
        print(json.dumps(evaluate_yolo(args.split, output_dir), indent=2))
    if not args.skip_autoencoder:
        print("Running autoencoder evaluation on the validation split...")
        print(json.dumps(evaluate_autoencoder(output_dir, args.limit_autoencoder), indent=2))
    print(f"Evaluation outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
