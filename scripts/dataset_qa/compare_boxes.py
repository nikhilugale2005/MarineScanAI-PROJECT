import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

from src.config import (
    DEFAULT_YOLO_CONFIDENCE,
    TEST_LABEL_DIR,
    YOLO_CHECKPOINT_PATH,
    YOLO_NMS_IOU,
)


def calculate_iou(box_a: list[float], box_b: list[float]) -> float:
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])
    intersection = max(0.0, x_right - x_left) * max(0.0, y_bottom - y_top)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare predicted boxes with YOLO labels for one image.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--label", type=Path)
    parser.add_argument("--labels-dir", type=Path, default=TEST_LABEL_DIR)
    parser.add_argument("--model", type=Path, default=YOLO_CHECKPOINT_PATH)
    parser.add_argument("--confidence", type=float, default=DEFAULT_YOLO_CONFIDENCE)
    parser.add_argument("--nms-iou", type=float, default=YOLO_NMS_IOU)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    label_path = args.label or args.labels_dir / f"{args.image.stem}.txt"
    output_path = args.output or args.image.with_name(f"{args.image.stem}_box_comparison.png")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    with Image.open(args.image) as source:
        image = source.convert("RGB")
        width, height = image.size
    ground_truth = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Expected five YOLO fields at {label_path}:{line_number}")
        class_id, center_x, center_y, box_width, box_height = map(float, fields)
        ground_truth.append(
            (
                int(class_id),
                [
                    (center_x - box_width / 2) * width,
                    (center_y - box_height / 2) * height,
                    (center_x + box_width / 2) * width,
                    (center_y + box_height / 2) * height,
                ],
            )
        )

    result = YOLO(str(args.model)).predict(
        source=str(args.image),
        conf=args.confidence,
        iou=args.nms_iou,
        verbose=False,
    )[0]
    predictions = []
    if result.boxes is not None:
        predictions = []
        if result.boxes is not None:
            predictions = [
                (int(class_id), [float(value) for value in box])
                for class_id, box in zip(result.boxes.cls.int().cpu().tolist(), result.boxes.xyxy.cpu().tolist())
            ]

    figure, axis = plt.subplots()
    axis.imshow(image)
    for class_id, box in ground_truth:
        axis.add_patch(
            plt.Rectangle(
                (box[0], box[1]), box[2] - box[0], box[3] - box[1],
                fill=False, edgecolor="lime", linewidth=2, label=f"Ground truth {class_id}",
            )
        )
    for class_id, box in predictions:
        axis.add_patch(
            plt.Rectangle(
                (box[0], box[1]), box[2] - box[0], box[3] - box[1],
                fill=False, edgecolor="red", linewidth=2, label=f"Prediction {class_id}",
            )
        )
    axis.set_axis_off()
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        axis.legend(unique.values(), unique.keys())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)

    for predicted_class, predicted_box in predictions:
        matches = [
            (true_class, calculate_iou(predicted_box, true_box))
            for true_class, true_box in ground_truth
        ]
        print(f"class={predicted_class} box={predicted_box} matches={matches}")
    print(f"Saved comparison: {output_path}")


if __name__ == "__main__":
    main()
