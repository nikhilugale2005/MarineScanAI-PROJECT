# MarineScanAI - Phase 0 Improvement Roadmap

This roadmap is a proposed plan only. No implementation beyond this audit was performed.

## Phase status

- **Phase 0:** Accepted and complete.
- **Phase 1:** Implementation complete; waiting for review and approval before Phase 2.
- **Phase 2:** Audit/provenance complete; expensive retraining explicitly not started.
- **Phase 3:** Audit/calibration safeguards complete; retraining not started.
- **Phase 4:** Weak checkpoint/root-cause report complete; retraining not started.
- **Phase 5:** Camera fairness/scope audit complete; retraining not started.
- **Phase 6:** Timestamp status and sensor safeguards complete.
- **Phase 7:** Bathymetry/3D separation audit complete.
- **Phase 8:** Application workflow consistency updates complete.
- **Phase 9:** Safe artifact lifecycle cleanup and tests complete.
- **Phase 10:** Local startup and test verification complete within available host limits; Docker unavailable.
- **Phase 11:** Documentation and phase reports complete.

## Guiding principles

- Preserve existing architecture and working UI.
- Do not overwrite existing checkpoints.
- Save every retrained checkpoint as a versioned artifact.
- Never modify raw datasets.
- Keep test sets untouched until final evaluation.
- Use validation for model and threshold selection.
- Do not combine model outputs into a synthetic risk probability.
- Keep live camera, sonar, telemetry, and bathymetry modalities separated.
- Mark weak or unlabeled capabilities clearly as experimental.

## Phase 1 - Dataset quality and leakage control

**Approval dependency:** Phase 0 acceptance.

Planned work:

- create or strengthen exact hash manifests;
- add near-duplicate review;
- validate image/label dimensions and invalid boxes;
- report empty labels/masks;
- report class distributions;
- verify train/val/test scene independence;
- investigate DRISHTI/SubPipeMini2 timestamp overlap;
- preserve official splits;
- build dataset audit reports and compatibility documentation.

Expected files:

- dataset audit scripts/tests;
- manifest/report outputs;
- dataset documentation;
- no raw dataset edits.

Stop after Phase 1 and present the dataset report for approval.

## Phase 2 - Sonar YOLO

Priority actions:

1. identify the exact source of the historical `3d02be38` YOLO checkpoint;
2. compare it with current `e09286d2`;
3. select or retrain a versioned YOLOv8n checkpoint;
4. investigate ghost-net and crab-pot coverage;
5. rebuild test evaluation for the exact final checkpoint;
6. include F1, PR curves, per-class false positives/negatives, and qualitative examples.

Candidate configuration must be supported by evidence and GPU memory:

- YOLOv8n or a justified stronger variant;
- 640px initially;
- RTX 3060-safe batch size;
- workers 0;
- validation-based checkpoint selection;
- test split reserved;
- documented augmentations and early stopping.

No training should begin until an implementation plan is approved.

## Phase 3 - Sonar autoencoder

Planned investigation:

- training split and preprocessing;
- reconstruction quality;
- MSE distributions;
- high-error examples;
- intensity-only reconstruction risks;
- denoising/regularization/loss alternatives;
- validation-only threshold calibration;
- test preservation.

Do not claim anomaly accuracy without ground-truth anomalies.

## Phase 4 - Shipwreck U-Net

Planned root-cause work:

- mask semantics and pairing;
- foreground/background balance;
- crop sampling;
- loss and threshold;
- sliding-window overlap;
- empty-mask metrics;
- train/validation/test split.

Candidate improvements may include validation threshold tuning, focal loss, foreground-aware sampling, schedule/early stopping, and architecture memory tradeoffs. No retraining without evidence and approval.

## Phase 5 - Camera models

Planned work:

- rank current camera YOLO/DeepLab/ResNet/EfficientNet using validation results;
- document why every retained model is justified;
- avoid four-class claims on Marseille test;
- improve label/crop/mask conversion;
- retain all camera models camera-only by default.

## Phase 6 - Sensor and multimodal integration

Planned work:

- configurable synchronization tolerance;
- unmatched/missing timestamp handling;
- HF/LF stream pairing verification;
- Isolation Forest feature and threshold audit;
- SeaClear2.0 separate-label pairing display;
- investigate a learned fusion experiment only if synchronized labels and split feasibility support it.

## Phase 7 - Bathymetry and 3D

Planned work:

- verify CRS and vertical datum;
- separate measured and interpolated cells;
- improve labels and interaction;
- preserve explicit illustrative sonar geometry;
- prohibit detections overlay until geographic relation is verified.

## Phase 8 - Application workflow

Planned work:

- improve partial failures and progress reporting;
- verify image/folder/ZIP/resume/cancel behavior;
- improve queue reasons and status updates;
- correct history reopening and deletion;
- clean stale legacy state;
- improve Dashboard and Settings accuracy.

## Phase 9 - Database, security, reliability

Planned work:

- artifact lifecycle tests;
- no deletion of files referenced by another record;
- temporary workspace cleanup rules;
- database failure and migration tests;
- documentation of no auth/encryption/shared service.

## Phase 10 - Testing and deployment

Planned work:

- rerun complete tests;
- add new feature tests;
- measure CPU/GPU memory and inference time;
- verify Docker build;
- verify Streamlit local startup;
- verify GitHub Actions.

## Phase 11 - Documentation

Planned documentation after implementation:

- PROJECT_INFO
- README
- MODEL_DOCUMENTATION
- DATASET_DOCUMENTATION
- TRAINING_GUIDE
- EVALUATION_REPORT
- SYSTEM_ARCHITECTURE
- KNOWN_LIMITATIONS
- CHANGELOG
- per-phase reports under `reports/improvement/`.

## Approval required before Phase 1

Phase 0 audit files have been created. Review and explicitly approve the next phase before any source, dataset, checkpoint, or configuration change.
