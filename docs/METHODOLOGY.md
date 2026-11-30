# MarineScanAI Methodology

## Dataset preparation

The dataset configuration at `drishti.yaml` points to `drishti_dataset/{train,val,test}/images` and YOLO-format labels. The local release contains 3,875 training, 630 validation, and 700 test images. Its dataset card describes Lee speckle filtering and CLAHE as already applied. Do not apply those filters again to these prepared tiles. The dashboard’s inference preprocessing is grayscale conversion, resize to 128 × 128, and tensor scaling for the autoencoder; YOLO receives the uploaded RGB image through Ultralytics.

Dataset class IDs are: 0 crab_pot, 1 submarine_pipeline, 2 shipwreck, 3 ghost_net, and 4 mine_cylinder. The local release states that crab-pot images are omitted and ghost-net samples are synthetic. Attribution and CC-BY-SA-4.0 terms are in `drishti_dataset/README.md`.

## YOLOv8 architecture and workflow

The application loads a pre-trained YOLOv8n-family detector using Ultralytics. The general detector consists of a feature-extracting backbone, multi-scale feature aggregation neck, and detection head that predicts class scores and bounding boxes. At inference, the app uses image size 640, adjustable confidence, and NMS IoU 0.5.

The recorded training arguments specify `yolov8n.pt`, 30 epochs, 640 image size, batch 4, pretrained weights, seed 0, deterministic mode, and workers 0. The evaluation run used the primary checkpoint, split `test`, image size 640, batch 4, workers 0, confidence 0.001 for metric curves, and NMS IoU 0.7. Ultralytics generated its confusion matrix; matching uses IoU 0.45. This distinction matters: the app’s NMS IoU 0.5 and confidence control are operational inference settings, while the full split metrics use the documented validator configuration.

## Convolutional autoencoder architecture

The input is one grayscale image at 128 × 128 with values in `[0, 1]`. Four stride-2 `Conv2d` layers map channels 1→16→32→64→128, each followed by in-place ReLU. Four stride-2 `ConvTranspose2d` layers map 128→64→32→16→1, with ReLU between layers and Sigmoid at output. The reconstruction has shape `(batch, 1, 128, 128)`.

## Training methodology (existing artifacts)

The training script configures 10 epochs, batch size 16, Adam, learning rate 0.001, and mean squared error. Dataset loading scans common raster formats and applies grayscale/128×128 preprocessing. This describes the current training script; it is not a claim that training was repeated during final evaluation. Neither trained checkpoint was modified.

## Evaluation methodology

### Detection

`src/evaluate_models.py` evaluates the configured test split through Ultralytics using the model’s validator. It saves aggregate precision, recall, mAP@50, mAP@50–95, per-class results, confusion matrix CSV/PNG, and configuration/checkpoint SHA-256 metadata into a new output directory. It refuses to overwrite an existing output directory. Precision/recall are the validator-reported operating point, and mAP is computed from its confidence-ranked precision-recall curves.

Confusion-matrix layout is rows = predicted class and columns = true class, with a final background row/column. The image-level false-positive/false-negative counts reported from this matrix use the evaluation `conf=0.001` and matching IoU 0.45. They are intentionally documented with that threshold, because many low-confidence boxes enter this matrix.

### NMS diagnostic

A separate small diagnostic compared NMS IoU 0.7 and 0.5 at confidence 0.25 on 23 labeled shipwreck test images. Ground-truth match uses class agreement and box IoU ≥0.5. Results: detections 35 vs 32, 18 matched ground-truth objects at both settings, and duplicate hits on matched ground truth 1 vs 0. It is not a full dataset evaluation.

### Autoencoder reconstruction error

For each validation image, the script computes per-image pixelwise MSE:

`MSE = mean((input - reconstruction) ** 2)`

It reports distribution statistics, threshold counts, a CSV of per-image scores, a histogram, and three high-/low-error comparison plots. No anomaly classification metrics are computed because anomaly ground-truth labels are unavailable.

## Anomaly-threshold calibration

`results/autoencoder/anomaly_threshold.json` contains the 95th percentile of validation reconstruction MSE: `0.01457054503262043`. This is a provisional review cutoff. Above-threshold means “review suggested,” not “anomaly confirmed.” Its behavior is summarized with validation-set counts and remains dependent on the current mixed-class training/validation distribution.

## Dashboard integration

The dashboard independently runs object detection and reconstruction. YOLO provides category scores and localization; the autoencoder provides a reconstruction, scalar MSE, and absolute-error map. The app’s human-review section lists no-detection cases, low-confidence boxes (<0.50), and threshold exceedance. It does not combine unrelated model outputs into one score.
