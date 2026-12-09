# MarineScanAI evaluation report

## Scope
- Verified the existing YOLO checkpoint and autoencoder checkpoint without retraining.
- Re-tested the known shipwreck benchmark image used in the project.
- Validated the threshold source file and the Streamlit dashboard workflow.

## Measured results
### YOLO detection on `wreckR_ship-410_png.rf.5dc8d3d148e5bcce1a56eeede74ef4c6.jpg`
| Confidence threshold | Detections | Confidence scores |
|---|---:|---|
| 0.10 | 1 | [0.7389630079] |
| 0.25 | 1 | [0.7389630079] |
| 0.40 | 1 | [0.7389630079] |

Observation: the benchmark image contains one clear shipwreck detection at all tested thresholds, with the same confidence score in this run.

### Autoencoder reconstruction and anomaly score
- Threshold source: `results/autoencoder/anomaly_threshold.json`
- Loaded threshold: `0.01457054503262043`
- Reconstruction MSE for the benchmark image: `0.005885398481041193`
- Decision: `False` (not above the provisional review cutoff)
- Reconstruction output shape: `(1, 1, 128, 128)`

This confirms the anomaly pipeline is functioning and that the review threshold is being used as intended: a provisional review flag, not a confirmed debris classification.

## Dashboard checks
- Streamlit app starts successfully.
- Image upload works for the benchmark sample.
- YOLO detection output renders.
- Autoencoder reconstruction and error heatmap render.
- Download buttons are present and generated for the annotated detection image and reconstruction image.

## Limitations and caveats
- The current YOLO validation is not a full-dataset benchmark; it was checked on a representative shipwreck sample rather than running the entire test set.
- The autoencoder threshold remains a provisional validation threshold, not a verified anomaly classifier or debris detector.
- This workflow is intended to preserve the existing trained models and keep evaluation practical for the current hardware setup.

## Completed functionality
- Model loading and checkpoint validation
- Threshold loading from JSON
- Single-image YOLO detection with threshold tuning
- Autoencoder reconstruction and MSE-based review guidance
- Streamlit upload + analysis + download workflow
- Concise project evaluation summary
