# MarineScanAI Project Report

## Abstract

MarineScanAI is a side-scan sonar image review application that integrates a YOLOv8 object detector and a convolutional autoencoder in a Streamlit dashboard. YOLOv8 reports object classes, bounding boxes, and confidence scores. The autoencoder reconstructs a grayscale image and reports mean squared reconstruction error (MSE), which is compared with a provisional validation-derived threshold to support human review. The two outputs remain independent; reconstruction error is not a debris probability or a confirmed anomaly classification.

The existing detector was evaluated on all 700 images in the configured test split. It achieved precision 0.712285, recall 0.662486, mAP@50 0.655956, and mAP@50–95 0.524320. Class behavior is uneven, and the dataset itself identifies synthetic-only ghost-net examples, no local crab-pot test examples, class imbalance, and a pending site-disjoint audit. The existing autoencoder was evaluated on all 630 validation images; its mean per-image MSE was 0.006298663679947259, and 32 images exceeded the provisional 0.01457054503262043 review threshold. Since the dataset has no anomaly ground-truth labels, anomaly-detection accuracy is not reported.

## Introduction

Side-scan sonar imagery is noisy and visually different from conventional optical imagery. This project demonstrates a practical review interface that applies a detector trained for configured marine-object classes and a separate reconstruction model to the same uploaded image. The dashboard is intended as a decision-support prototype, not an autonomous operational system.

## Problem statement

Reviewers need a way to inspect sonar imagery for known object categories while also seeing images that reconstruct unusually poorly relative to validation data. The detector provides class-specific localization. The autoencoder provides a separate image-level reconstruction signal. Without validated anomaly labels, that signal can prioritize review but cannot establish whether an image contains debris.

## Objectives

1. Load and run the existing YOLOv8 detector without retraining.
2. Display class, confidence, and bounding-box results for multiple detections.
3. Reconstruct uploaded images using the existing convolutional autoencoder.
4. Compute MSE and an absolute pixel-error visualization.
5. Apply the provisional review threshold without expressing it as a probability.
6. Preserve independent model outputs, provide downloadable imagery, and document measured scope and limitations.

## Proposed solution

The Streamlit app accepts JPG, JPEG, PNG, and BMP images. YOLOv8 predicts boxes at 640-pixel inference size with a user-adjustable confidence threshold and NMS IoU 0.5. The autoencoder receives a one-channel 128 × 128 tensor in `[0, 1]`, returns an image of the same dimensions, and is evaluated with mean pixelwise squared error. The dashboard renders predictions, reconstruction, heatmap, separate review reasons, and image downloads.

## System architecture

![Overall MarineScanAI architecture](project_architecture.png)

Detailed block diagrams and data-flow notes are available in [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md) and [`diagrams/`](diagrams/).

## Dataset description

The local dataset has YOLO-format train/validation/test splits of 3,875, 630, and 700 image-label pairs, respectively. It configures five IDs: `crab_pot`, `submarine_pipeline`, `shipwreck`, `ghost_net`, and `mine_cylinder`. The dataset card states CC-BY-SA-4.0, identifies upstream dataset sources, and explains that crab-pot examples are omitted from this release and ghost-net examples are synthetic. It also notes that site-disjoint splits have not been verified and that test tiles intentionally include overlapping retiles. Full attribution is retained in the dataset’s own README; see [LIMITATIONS.md](LIMITATIONS.md).

## Methodology and model implementation

### YOLOv8

The trained detector is loaded via Ultralytics from the explicit primary path `runs/detect/runs/detect/shipwreck_experiment/weights/best.pt`; the app does not silently substitute the separate fallback run. The recorded training config used `yolov8n.pt`, 30 epochs, image size 640, batch size 4, pretrained initialization, seed 0, and zero data-loader workers. No training was run as part of this finalization.

### Convolutional autoencoder

The encoder comprises four stride-2 convolutions with channel widths 1→16→32→64→128, each followed by ReLU. The decoder comprises four stride-2 transposed convolutions with widths 128→64→32→16→1, intermediate ReLUs, and a final Sigmoid. Training source configures grayscale 128 × 128 inputs, 10 epochs, batch size 16, Adam with learning rate 0.001, and MSE loss. The pre-existing checkpoint was preserved.

### Human review

Review signals are independently displayed: no detection at the selected confidence threshold, detections with confidence below 0.50, and reconstruction MSE above the provisional threshold. These are review prompts. Absence of a prompt is not a guarantee of no missed objects or anomalies.

See [METHODOLOGY.md](METHODOLOGY.md) for exact processing and metric definitions.

## Results

### Complete YOLO test split

Run on 2026-11-05 using the existing primary checkpoint and all 700 configured test images:

| Metric | Result |
|---|---:|
| Precision | 0.712285 |
| Recall | 0.662486 |
| mAP@50 | 0.655956 |
| mAP@50–95 | 0.524320 |

| Class | Instances | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|---:|
| crab_pot | 0 | N/A | N/A | N/A | N/A |
| submarine_pipeline | 174 | 0.984153 | 0.988506 | 0.990728 | 0.802296 |
| shipwreck | 525 | 0.463622 | 0.380952 | 0.379860 | 0.206190 |
| ghost_net | 120 | 0.993161 | 1.000000 | 0.995000 | 0.972168 |
| mine_cylinder | 82 | 0.408204 | 0.280488 | 0.258237 | 0.116626 |

![Per-class YOLO performance](../results/evaluations/final_20261105/per_class_performance.png)

The confusion matrix and run configuration are in `results/evaluations/final_20261105/`. The confusion-matrix error counts use confidence 0.001 and the validator’s IoU matching threshold 0.45; they are not counts at the dashboard’s default confidence 0.25.

### Autoencoder validation split

All 630 validation images were evaluated with the existing checkpoint. Mean MSE was 0.006298663679947259, median MSE 0.005385626340284944, standard deviation 0.004364572268868009, p95 0.01457054503262043, p99 0.018229662477970136, and maximum 0.02542632445693016. Thirty-two images exceeded the provisional threshold; 598 were at or below it. The largest-error image in this run was `synth_ghost_net_00017.png`; the smallest-error sample was a background image. These are error-ranked examples, not anomaly ground-truth classifications.

The separate single-image benchmark is documented in [results/evaluation_report.md](../results/evaluation_report.md).

## Discussion

The newly measured test metrics reproduce the user-provided historical aggregate metrics when rounded to three decimal places. Per-class scores confirm that aggregate metrics conceal large class differences: shipwreck and mine-cylinder performance is notably lower than submarine-pipeline and ghost-net results. The dataset card’s synthetic-only ghost-net caveat and missing crab-pot test support affect interpretation. NMS IoU 0.5 was compared on 23 labeled shipwreck test images: detection count changed 35→32, 18 ground-truth matches were preserved, and duplicate hits on a matched object changed 1→0. This targeted comparison does not constitute a full NMS sweep.

## Limitations

- The dataset’s shipwreck split is not confirmed site-disjoint; spatially overlapping retiles may create optimistic or correlated measurements.
- Ghost-net test examples are synthetic-on-synthetic.
- The local release has no crab-pot examples, so its detector performance is unmeasured on that class.
- Autoencoder training includes mixed object/background categories, and there are no anomaly labels for accuracy or calibration validation.
- The threshold is a provisional 95th-percentile MSE cutoff and not a probability.
- Confusion-matrix error counts at confidence 0.001 include low-score predictions and should not be confused with dashboard-threshold performance.
- The dashboard is a human-review prototype and has not been validated for field deployment.

See [LIMITATIONS.md](LIMITATIONS.md).

## Future scope

1. Obtain site-disjoint, independently labeled evaluation data.
2. Collect expert anomaly labels and define a protocol before measuring anomaly precision/recall.
3. Evaluate confidence/IoU operating points on a pre-registered validation protocol.
4. Add reviewer feedback capture and a deployment/security assessment.
5. Choose an explicit software license and provide a stable approved checkpoint distribution location.

## Conclusion

MarineScanAI is an executable demonstration using existing trained artifacts, a measured full test-split detector evaluation, a full validation-split reconstruction analysis, and a functioning human-review dashboard. Its results support a limited academic demonstration; they do not justify claims of field readiness or validated anomaly classification.

## References

- DRISHTI dataset project and component-source credits: see the supplied [`drishti_dataset/README.md`](../drishti_dataset/README.md) and its CC-BY-SA-4.0 terms.
- Ultralytics YOLO documentation: https://docs.ultralytics.com/
- PyTorch documentation: https://pytorch.org/docs/stable/
- Streamlit documentation: https://docs.streamlit.io/
