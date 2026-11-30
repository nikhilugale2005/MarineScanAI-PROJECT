import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    SHIPWRECK_CLASS_ID,
    SHIPWRECK_DIAGNOSTIC_MAX_IMAGES,
    TEST_IMAGE_DIR,
    TEST_LABEL_DIR,
    YOLO_FALLBACK_CHECKPOINT_PATH,
    YOLO_IMAGE_SIZE,
    YOLO_METRIC_CONFIDENCE,
    YOLO_NMS_IOU,
)

# ==================================================
# STEP 1: CONFIGURATION
# ==================================================

LABEL_DIR = TEST_LABEL_DIR
IMAGE_DIR = TEST_IMAGE_DIR

MODEL_PATH = YOLO_FALLBACK_CHECKPOINT_PATH

# Use a low threshold for diagnostic analysis.
CONFIDENCE_THRESHOLD = YOLO_METRIC_CONFIDENCE
NMS_IOU_THRESHOLD = YOLO_NMS_IOU

# Start with a small sample.
MAX_IMAGES = SHIPWRECK_DIAGNOSTIC_MAX_IMAGES


# ==================================================
# STEP 2: CHECK REQUIRED PATHS
# ==================================================

for path in [LABEL_DIR, IMAGE_DIR, MODEL_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required path not found: {path}")

print("All required paths found.")


# ==================================================
# STEP 3: FIND IMAGES WITH SHIPWRECK ANNOTATIONS
# ==================================================

label_files = []

for label_path in LABEL_DIR.glob("*.txt"):
    lines = label_path.read_text().splitlines()

    has_shipwreck = any(
        line.strip()
        and int(line.split()[0]) == SHIPWRECK_CLASS_ID
        for line in lines
    )

    if has_shipwreck:
        label_files.append(label_path)

label_files.sort()

print("Images containing shipwreck annotations:", len(label_files))

# Limit the evaluation to a small sample.
label_files = label_files[:MAX_IMAGES]

print("Images selected for evaluation:", len(label_files))


# ==================================================
# STEP 4: DEFINE THE IoU FUNCTION
# ==================================================

def calculate_iou(box_a, box_b):
    """
    Calculate IoU between two boxes.

    Each box uses:
    [x1, y1, x2, y2]
    """

    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])

    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    intersection_width = max(0, x_right - x_left)
    intersection_height = max(0, y_bottom - y_top)

    intersection_area = intersection_width * intersection_height

    area_a = (
        max(0, box_a[2] - box_a[0])
        * max(0, box_a[3] - box_a[1])
    )

    area_b = (
        max(0, box_b[2] - box_b[0])
        * max(0, box_b[3] - box_b[1])
    )

    union_area = area_a + area_b - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


# ==================================================
# STEP 5: LOAD THE TRAINED MODEL
# ==================================================

model = YOLO(MODEL_PATH)

print("Trained YOLO model loaded.")


# ==================================================
# STEP 6: EVALUATE THE SELECTED IMAGES
# ==================================================

image_results = []

# Statistics grouped by confidence threshold.
threshold_statistics = defaultdict(
    lambda: {
        "ground_truth_count": 0,
        "prediction_count": 0,
        "matched_count": 0,
    }
)

# Check model behavior at several confidence thresholds.
CONFIDENCE_THRESHOLDS = [0.001, 0.01, 0.1]


for index, label_path in enumerate(label_files, start=1):

    # Find the matching image.
    image_path = IMAGE_DIR / f"{label_path.stem}.jpg"

    if not image_path.exists():
        print(f"Skipping missing image: {image_path.name}")
        continue

    # Read image dimensions.
    with Image.open(image_path) as image:
        image_width, image_height = image.size

    # Read ground-truth annotations.
    ground_truth_boxes = []

    for line in label_path.read_text().splitlines():

        if not line.strip():
            continue

        values = line.split()

        class_id = int(values[0])

        # We only evaluate shipwrecks.
        if class_id != SHIPWRECK_CLASS_ID:
            continue

        x_center = float(values[1])
        y_center = float(values[2])
        box_width = float(values[3])
        box_height = float(values[4])

        # Convert normalized coordinates into pixels.
        x1 = (x_center - box_width / 2) * image_width
        y1 = (y_center - box_height / 2) * image_height

        x2 = (x_center + box_width / 2) * image_width
        y2 = (y_center + box_height / 2) * image_height

        ground_truth_boxes.append([x1, y1, x2, y2])

    if not ground_truth_boxes:
        continue

    # Run YOLO once using the lowest diagnostic threshold.
    result = model.predict(
        source=str(image_path),
        imgsz=YOLO_IMAGE_SIZE,
        conf=min(CONFIDENCE_THRESHOLDS),
        iou=NMS_IOU_THRESHOLD,
        verbose=False,
    )[0]

    # Extract shipwreck predictions only.
    predictions = []

    for box in result.boxes:

        predicted_class = int(box.cls[0].item())

        if predicted_class != SHIPWRECK_CLASS_ID:
            continue

        coordinates = box.xyxy[0].tolist()
        confidence = box.conf[0].item()

        predictions.append(
            {
                "box": coordinates,
                "confidence": confidence,
            }
        )

    # Compare every ground-truth box with every prediction.
    # Record the highest IoU for each ground-truth object.
    best_ious = []

    for ground_truth_box in ground_truth_boxes:

        best_iou = 0.0
        best_confidence = 0.0

        for prediction in predictions:

            iou = calculate_iou(
                ground_truth_box,
                prediction["box"],
            )

            if iou > best_iou:
                best_iou = iou
                best_confidence = prediction["confidence"]

        best_ious.append(
            {
                "iou": best_iou,
                "confidence": best_confidence,
            }
        )

    # Summarize this image.
    image_best_iou = max(
        (item["iou"] for item in best_ious),
        default=0.0,
    )

    image_results.append(
        {
            "image": image_path.name,
            "ground_truth_count": len(ground_truth_boxes),
            "prediction_count": len(predictions),
            "best_iou": image_best_iou,
            "ground_truth_best_ious": best_ious,
        }
    )

    # Analyze what survives different confidence thresholds.
    for threshold in CONFIDENCE_THRESHOLDS:

        kept_predictions = [
            prediction
            for prediction in predictions
            if prediction["confidence"] >= threshold
        ]

        stats = threshold_statistics[threshold]

        stats["ground_truth_count"] += len(ground_truth_boxes)
        stats["prediction_count"] += len(kept_predictions)

        # Count ground-truth objects with at least one
        # prediction whose IoU is >= 0.5 at this threshold.
        matched_ground_truth = 0

        for ground_truth_box in ground_truth_boxes:

            best_iou = max(
                (
                    calculate_iou(
                        ground_truth_box,
                        prediction["box"],
                    )
                    for prediction in kept_predictions
                ),
                default=0.0,
            )

            if best_iou >= 0.5:
                matched_ground_truth += 1

        stats["matched_count"] += matched_ground_truth

    print(
        f"[{index}/{len(label_files)}] "
        f"{image_path.name} | "
        f"GT shipwrecks: {len(ground_truth_boxes)} | "
        f"Predictions: {len(predictions)} | "
        f"Best IoU: {image_best_iou:.4f}"
    )


# ==================================================
# STEP 7: PRINT OVERALL RESULTS
# ==================================================

print("\n" + "=" * 60)
print("SHIPWRECK EVALUATION SUMMARY")
print("=" * 60)

print("Images successfully evaluated:", len(image_results))

total_ground_truth = sum(
    item["ground_truth_count"]
    for item in image_results
)

print("Total ground-truth shipwrecks:", total_ground_truth)

if image_results:

    average_best_iou = sum(
        item["best_iou"]
        for item in image_results
    ) / len(image_results)

    print(
        "Average per-image best IoU:",
        round(average_best_iou, 4),
    )

    print("\nImages with the lowest best IoU:")

    for item in sorted(
        image_results,
        key=lambda result: result["best_iou"],
    )[:5]:

        print(
            f"{item['image']} | "
            f"Best IoU: {item['best_iou']:.4f}"
        )


# ==================================================
# STEP 8: COMPARE CONFIDENCE THRESHOLDS
# ==================================================

print("\n" + "=" * 60)
print("CONFIDENCE THRESHOLD COMPARISON")
print("=" * 60)

for threshold in CONFIDENCE_THRESHOLDS:

    stats = threshold_statistics[threshold]

    gt_count = stats["ground_truth_count"]
    prediction_count = stats["prediction_count"]
    matched_count = stats["matched_count"]

    recall_at_iou_05 = (
        matched_count / gt_count
        if gt_count > 0
        else 0.0
    )

    print(f"\nConfidence threshold: {threshold}")
    print("Ground-truth objects:", gt_count)
    print("Predicted shipwreck boxes:", prediction_count)
    print("Ground-truth objects with IoU >= 0.5:", matched_count)
    print("Diagnostic recall at IoU >= 0.5:", round(recall_at_iou_05, 4))


# ==================================================
# STEP 9: SAVE THE RESULTS
# ==================================================

output_path = Path("shipwreck_evaluation_results.csv")

with output_path.open("w", encoding="utf-8", newline="") as file:

    file.write(
        "image,ground_truth_count,prediction_count,best_iou\n"
    )

    for item in image_results:

        file.write(
            f"{item['image']},"
            f"{item['ground_truth_count']},"
            f"{item['prediction_count']},"
            f"{item['best_iou']:.6f}\n"
        )

print("\nResults saved to:", output_path.resolve())