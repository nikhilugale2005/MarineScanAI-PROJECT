# Limitations and Submission Readiness

## Dataset limitations

- The dataset card identifies the local release as CC-BY-SA-4.0 and requires attribution to DRISHTI and its upstream data sources; derivative datasets inherit share-alike obligations. Preserve `drishti_dataset/README.md` attribution when redistributing.
- The local release has no `crab_pot` instances, so class 0 has no measured test performance.
- Ghost-net examples in the release are synthetic; ghost-net scores are synthetic-on-synthetic and not field performance.
- The dataset README states site-disjoint shipwreck splitting has not been verified. Repeated/overlapping tiles may correlate across splits.
- The test split is described as deliberately challenging and re-tiled with overlap; compare results with other work only when split protocols match.

## Model limitations

- YOLO performance varies substantially by class: the measured shipwreck and mine-cylinder scores are weaker than submarine-pipeline and ghost-net scores.
- Confusion-matrix false-positive counts are from the validator’s low confidence cutoff (0.001), not the dashboard default confidence. A dedicated full-test confusion matrix at the app operating point was not calculated.
- The NMS IoU comparison involved only 23 shipwreck images and one candidate setting; it does not establish a globally optimal NMS threshold.
- Input sonar images can differ from training data in sensor, range, speckle, orientation, or preprocessing.

## Autoencoder and threshold limitations

- Autoencoder training uses mixed object and background content, rather than a verified anomaly-free normal-only dataset. High MSE does not identify a debris type or confirm an anomaly.
- No ground-truth anomaly labels were identified, so ROC/AUC, anomaly precision/recall, and threshold classification accuracy cannot be reported.
- The 95th-percentile validation cutoff is provisional and data-dependent. A score below it does not guarantee absence of anomalies; a score above it only suggests human review.
- Reconstruction MSE is not a probability and must not be presented as one.

## Human review

The dashboard prompts review for a reconstruction score above threshold, any detection below confidence 0.50, and no detections. Those triggers are triage guidance. A reviewer must inspect the original image, detector boxes, and reconstruction visualization; no-trigger output is not proof of safety or absence.

## Hardware and reproducibility

The full test evaluation completed on the available RTX 3060 Laptop GPU with conservative batch size 4 and workers 0. Other environments may need a CPU run or a compatible PyTorch/CUDA build. The evaluator writes to a new output folder and refuses to overwrite one. Record package versions and the checkpoint hash when reproducing.

## Repository and licensing readiness

- The DRISHTI data license is stated in its local dataset card. Attribution must be retained, and public redistribution must respect CC-BY-SA-4.0 and upstream dataset licenses.
- The project software license has not been selected; no license grant is implied by this repository.
- YOLO checkpoints are ignored by `*.pt` and are not tracked in the current Git tree. Provide them through approved artifact hosting if needed; verify the SHA-256 recorded in the evaluation output.
- The autoencoder `.pth` and many generated prediction images under `runs/` are already tracked in the existing Git history. New `.gitignore` rules do not untrack already tracked content. Before public submission, review the tracked file list and decide whether to untrack generated artifacts while preserving local copies. Do not rewrite or delete existing history without explicit project-owner approval.
- No Git remote is configured in the inspected checkout. No push was performed.
- A dashboard screenshot should be captured from the target environment before a presentation; the repository currently contains model-comparison/evaluation figures but not a fresh dashboard capture.
