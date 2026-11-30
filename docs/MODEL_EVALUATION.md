# MarineScanAI Model Evaluation

## Run record and reproducibility

- Evaluation date: 2026-11-05.
- YOLO split: all 700 images under the configured test split.
- Autoencoder split: all 630 validation images.
- Hardware/runtime reported by Ultralytics: NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB; Python 3.11.9; PyTorch 2.14.1+cu130; Ultralytics 8.4.185.
- Existing YOLO checkpoint: `runs/detect/runs/detect/shipwreck_experiment/weights/best.pt`.
- Checkpoint SHA-256: `3d02be382d82f6e29cbf456d2bca6a9bd1a06d06d26aec8425266fd8cca8e6d8`.
- Existing autoencoder checkpoint: `models/sonar_autoencoder.pth`.
- YOLO configuration: image size 640, batch 4, workers 0, confidence 0.001 for validator curves, NMS IoU 0.7, plots enabled.
- Evaluation artifacts: `results/evaluations/final_20261105/`.

The invocation is `python src\evaluate_models.py --split test --output-dir results\evaluations\final_20261105`. Existing results were not overwritten. The model was not trained or modified.

## Aggregate YOLO metrics: newly measured full test split

| Metric | Value |
|---|---:|
| Precision | 0.7122851197425327 |
| Recall | 0.6624864832392166 |
| mAP@50 | 0.655956250868372 |
| mAP@50–95 | 0.5243198813921472 |

The provided historical values (0.712, 0.663, 0.656, 0.524) match these new measurements rounded to three decimals. They should now be attributed to this recorded full-test evaluation; no separate older evaluation artifact for those rounded values was located before this run.

## Per-class results

| ID | Class | Test instances | Precision | Recall | mAP@50 | mAP@50–95 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | crab_pot | 0 | N/A | N/A | N/A | N/A |
| 1 | submarine_pipeline | 174 | 0.98415312 | 0.98850575 | 0.99072832 | 0.80229552 |
| 2 | shipwreck | 525 | 0.46362219 | 0.38095238 | 0.37986014 | 0.20618959 |
| 3 | ghost_net | 120 | 0.99316129 | 1.00000000 | 0.99500000 | 0.97216794 |
| 4 | mine_cylinder | 82 | 0.40820388 | 0.28048780 | 0.25823655 | 0.11662648 |

The previously supplied class mAP@50 figures (0.991, 0.380, 0.995, 0.258) correspond to the newly measured submarine-pipeline, shipwreck, ghost-net, and mine-cylinder results rounded to three decimals. Crab pot has no test instances in the local release and is not measurable here.

## Confusion matrix and error analysis

The confusion matrix is saved as `confusion_matrix.csv` and `confusion_matrix.png`. Ultralytics convention here is rows = predicted class, columns = true class; the final row/column represents background. At the validator confidence of 0.001 and matching IoU 0.45, class-specific background false-positive/false-negative counts were:

| Class | False positives | False negatives |
|---|---:|---:|
| crab_pot | 0 | 0 |
| submarine_pipeline | 161 | 0 |
| shipwreck | 23,310 | 95 |
| ghost_net | 76 | 0 |
| mine_cylinder | 3,973 | 4 |

The very large false-positive counts chiefly reflect the low confidence cutoff used while collecting detections for the validator; they are not counts at the dashboard’s 0.25 default. Class confusions are visible in off-diagonal cells (for example 4 mine-cylinder predictions on true shipwreck instances and 1 shipwreck prediction on a true mine-cylinder instance). A separate operating-point confusion matrix at confidence 0.25 was not generated.

## NMS duplicate diagnostic

On 23 labeled shipwreck images at confidence 0.25, default NMS IoU 0.7 produced 35 detections, 18 matches at ground-truth IoU ≥0.5, and 1 duplicate hit on a matched object. Candidate NMS IoU 0.5 produced 32 detections, the same 18 matches, and 0 duplicate hits. This diagnostic is subset-limited and does not prove that IoU 0.5 is optimal across all classes or the full test split.

## Autoencoder reconstruction-error evaluation

All 630 validation images were scored with the existing checkpoint and the same grayscale/128×128 preprocessing used by the dashboard.

| Statistic | MSE |
|---|---:|
| Mean | 0.006298663679947259 |
| Median | 0.005385626340284944 |
| Standard deviation | 0.004364572268868009 |
| Minimum | 0.000008783228622633033 |
| 95th percentile/provisional threshold | 0.01457054503262043 |
| 99th percentile | 0.018229662477970136 |
| Maximum | 0.02542632445693016 |

At the provisional threshold, 32 of 630 images were above it and 598 were at or below. The error-ranked high samples were `synth_ghost_net_00017.png` (0.02542632445693016), `wreckR_ship-028_png.rf.cf785926dbec52131cd1e95de48f0fee.jpg` (0.021552205085754395), and `wreckR_plane-039_png.rf.8545fb972e5d318d5b8b4b117de06c81.jpg` (0.019828587770462036). Low samples were background images with MSE values near 0.000009. Images and error distribution are saved with the JSON/CSV outputs.

These are reconstruction statistics, not anomaly detection accuracy. No anomaly ground-truth labels were found in the project’s YOLO detection labels. Mixed-class training also means that a reconstruction score may reflect content, noise, or image-domain differences rather than debris.

## Single-image benchmark

The authoritative `results/evaluation_report.md` reports one detection with confidence 0.7389630079 at each YOLO confidence 0.10, 0.25, and 0.40 on the specified `wreckR_ship-410` image. Its autoencoder MSE was 0.005885398481041193, below threshold 0.01457054503262043; output shape was `(1, 1, 128, 128)`. This is a single-image smoke benchmark, distinct from the full split metrics above.

## Generated files

- `yolo_evaluation.json`
- `per_class_metrics.csv`
- `per_class_performance.png`
- `confusion_matrix.csv`, `confusion_matrix.png`
- `autoencoder_evaluation.json`
- `autoencoder_per_image.csv`
- `autoencoder_error_distribution.png`
- `autoencoder_samples/` (three low- and three high-error image comparison plots)
