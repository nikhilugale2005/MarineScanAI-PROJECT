# MarineScanAI - Current Implementation and Technical Reference

Updated: 2026-12-08

This file describes the repository as implemented in the current checkout. It is based on source inspection, local manifests, saved evaluation artifacts, available checkpoints, configuration, and execution of the automated test suite. "Verified" means direct evidence exists in source, local files, or command output. "Not verified" means the repository does not provide enough evidence to establish the claim.

## 1. Project Overview

MarineScanAI is a local-first, Streamlit-based maritime inspection workstation. The implementation combines:

- a supervised ResNet-18 image-modality classifier with confidence-based abstention;
- side-scan sonar YOLOv8 object detection;
- a convolutional autoencoder for reconstruction-error review;
- a binary shipwreck U-Net;
- underwater-camera YOLO, semantic segmentation, and crop classifiers;
- SubPipe telemetry and SeaClear2.0 camera-sonar pairing utilities;
- real NOAA RB1601 multibeam bathymetry reconstruction;
- illustrative pixel-space 3D sonar visualizations;
- SQLite scan/history persistence and human-review decisions.

The application is not a unified predictor. Separate model outputs are presented side by side and human-review categories are deterministic rules. No model score is converted into a safety decision or combined risk probability.

The primary user workflow is batch staging and human review. Secondary pages expose experimental or exploratory analyses. Some capabilities exist as trained artifacts and UI pages, but several should not be considered production-validated.

## 2. Project Objectives

Implemented objectives:

1. Stage sonar and/or underwater-camera images individually, as folders, or inside ZIP archives.
2. Independently predict each image's modality; abstain to Unknown / Uncertain when its validation-derived confidence threshold is not met.
3. Allow manual modality confirmation and override before inference.
4. Offer only compatible algorithms for the selected modality and require the operator to select algorithms per image.
5. Run sonar YOLO/autoencoder only for sonar images and camera models only for underwater-camera images.
6. Save predicted/selected modality, confidence, override, selected models, model statuses, scan evidence, and reviewer decisions to local SQLite.
7. Reopen historical results without re-uploading the original image.
8. Export batch CSV, JSON, and selected image archives.
9. Keep experimental U-Net, camera-AI, sensor-fusion, and bathymetry tasks within their explicit modality/data boundaries.

The modality classifier is separate from object recognition: it predicts sonar versus camera imagery, not whether an image contains a shipwreck or other object. Unknown / Uncertain is a confidence-based abstention, not a trained third class. The classifier's reliability is limited to the tested datasets and must not be generalized to unseen devices or survey pipelines without additional evaluation.

Not established objectives:

- real-time AUV control;
- calibrated anomaly or safety classification;
- mosaicking, autonomous mapping, or SLAM;
- production authentication or shared multi-user persistence;
- verified end-to-end field performance.

## 3. Complete System Architecture

```mermaid
flowchart TD
  U[User browser] --> ST[Streamlit app.py]
  ST --> NAV[Sidebar navigation and session state]

  NAV --> UP[Upload staging]
  UP --> ZIP[Safe ZIP inspection]
  UP --> SHA[SHA-256 deduplication]
  SHA --> TMP[Temporary batch workspace]

  TMP --> MD[Supervised ResNet-18 modality classifier]
  MD -->|Low confidence / failure| CONF[Manual confirmation or override]
  MD -->|Confident prediction| CONF
  CONF --> ALG[Operator selects compatible algorithms per image]
  ALG -->|Sonar| YOLO[DRISHTI sonar YOLOv8]
  ALG -->|Sonar| AE[Sonar convolutional autoencoder]
  ALG -->|Underwater camera| CY[SeaClear camera YOLO]
  ALG -->|Underwater camera| DL[DeepLabV3+]
  ALG -->|Underwater camera| RN[ResNet18 classifier]
  ALG -->|Underwater camera| EF[EfficientNet-B0 classifier]
  YOLO --> DET[Boxes, classes, confidences]
  AE --> MSE[Reconstruction MSE and error map]
  DET --> RULES[Transparent review rules]
  MSE --> RULES
  CY --> COUT[Camera detections]
  DL --> COUT
  RN --> COUT
  EF --> COUT
  COUT --> DB[SQLite projects and scans]
  RULES --> DB
  DB --> HIST[Inspection History]
  RULES --> QUEUE[Inspection Queue]
  DB --> QUEUE
  QUEUE --> HUMAN[Human reviewer decision]
  HUMAN --> DB

  UP --> UNET[Separate AI4Shipwrecks U-Net task]
  DATA[Verified SeaClear2 / SubPipe pairs] --> SEN[Sensor pairing and telemetry tools]
  NOAA[NOAA RB1601 XYZ] --> BAT[Bathymetry reconstruction]
  QUEUE -. renders stored outputs; starts no model inference .-> HUMAN
  UNET -. separate optional task .-> HUMAN
  SEN -. requires source identity / timestamp match .-> HUMAN
  BAT -. separate geographic survey evidence .-> HUMAN
```

### Independent modalities

The source code keeps these pipelines separate:

| Pipeline | Trained/evaluated data | Runtime role |
|---|---|---|
| Sonar YOLOv8 | DRISHTI | Primary sonar object detection |
| Sonar autoencoder | DRISHTI train/val | Reconstruction-error review |
| Shipwreck U-Net | AI4Shipwrecks | Optional sonar foreground segmentation |
| Camera YOLO | SeaClear | Underwater-camera detection; exploratory on sonar tiles |
| DeepLabV3+ | SeaClear | Underwater-camera semantic segmentation |
| ResNet18/EfficientNet-B0 | SeaClear crops | Four coarse camera supergroups |
| Sensor fusion | SeaClear2.0 and SubPipe | Pair exploration and telemetry, not model fusion |
| Bathymetry | NOAA RB1601 | Real measured XYZ terrain |
| 3D sonar twin | Active source image and YOLO boxes | Illustrative visualization only |

No application code combines their scores into a final class or probability.

## 4. Repository Directory Structure

```text
MarineScanAI/
|-- app.py                         Streamlit application and orchestration
|-- src/                           Core algorithms, persistence, and dataset utilities
|   |-- batch_processing.py        Upload staging, review rules, priority rules
|   |-- modality_detection.py      ResNet-18 modality prediction and abstention
|   |-- model_routing.py           Modality-compatible algorithm routing and validation
|   |-- train_modality_classifier.py Train/calibrate/test modality classifier
|   |-- database.py                SQLite schema and CRUD
|   |-- inference.py               YOLO/autoencoder loading and reconstruction
|   |-- config.py                  Canonical paths, limits, and defaults
|   |-- camera_data.py             SeaClear datasets and YOLO conversion
|   |-- segmentation.py            U-Net data, tiles, metrics, checkpoint format
|   |-- sensor_fusion.py           Pair matching and NumPy Isolation Forest
|   |-- sonar_processing.py         CLAHE and SubPipe navigation helpers
|   |-- bathymetry.py              NOAA XYZ/XML parsing and gridding
|   |-- dataset_manifests.py       Leak-aware Phase 1 audit manifests
|   |-- train_*.py / evaluate_*.py Training and evaluation CLIs
|   `-- models/                    PyTorch architecture definitions
|-- ui/                            Streamlit and visualization modules
|-- scripts/                       Audit, download, and training entry points
|-- tests/                         Unit and Streamlit workflow modules
|-- models/                        Local checkpoint artifacts
|-- datasets/                      Raw/local datasets and archives
|-- datasets_derived/              Generated SeaClear YOLO data
|-- drishti_dataset/               DRISHTI YOLO split
|-- dataset_audit_reports/         Read-only audit reports/manifests
|-- results/                       Threshold, evaluations, and inspection history
|-- assets/                        Logo and watermark
|-- runs/                          Ultralytics training outputs
|-- weights/                       Historical/other weight storage
|-- marinescanai.db                 Default local SQLite database
|-- drishti.yaml                   YOLO dataset YAML
|-- requirements.txt               Python dependencies
|-- packages.txt                   Docker system packages
|-- Dockerfile                     CPU-oriented container
|-- .streamlit/config.toml         Streamlit theme and upload setting
`-- .github/workflows/tests.yml     Ubuntu/CPython 3.11.9 unittest CI
```

### Important source responsibilities

| File | Verified responsibility |
|---|---|
| `app.py` | Main startup, model loading, 11 configured pages, queue, review, exports |
| `src/config.py` | Canonical checkpoint, dataset, evaluation, threshold, and upload limits |
| `src/batch_processing.py` | Safe staging, exact-file deduplication, independent failure handling, review rules |
| `src/modality_detection.py` | Image-level sonar/camera classifier loading, preprocessing, score thresholding |
| `src/model_routing.py` | Per-image modality choices, compatible algorithm lists, selection validation |
| `src/train_modality_classifier.py` | Supervised transfer-learning training, validation calibration, held-out tests |
| `src/database.py` | WAL SQLite persistence and migrations |
| `src/inference.py` | 128x128 grayscale reconstruction, threshold loading, model loading |
| `src/segmentation.py` | AI4Shipwrecks tile/pair validation and sliding-window U-Net scores |
| `src/models/unet.py` | 1-channel 16-base-channel U-Net |
| `src/models/autoencoder.py` | Sonar autoencoder architecture |
| `src/camera_data.py` | SeaClear COCO manifest, crops, segmentation masks, YOLO conversion |
| `src/sensor_fusion.py` | SeaClear2.0/SubPipe matching and pure-NumPy Isolation Forest |
| `src/bathymetry.py` | Validated XYZ parsing and local-neighbor gridding |
| `ui/multimodal_views.py` | Shipwreck, camera, sensor-fusion, and bathymetry views |
| `ui/sonar_visualization.py` | 3D illustrative sonar surface, heatmap, and twin |

## 5. Dataset Inventory

### DRISHTI

- Location: `drishti_dataset/`
- Modality: side-scan sonar in YOLO format.
- Verified split counts: 3,875 train images/labels, 630 val images/labels, 700 test images/labels.
- Classes: IDs 0-4: `crab_pot`, `submarine_pipeline`, `shipwreck`, `ghost_net`, `mine_cylinder`.
- Annotation format: YOLO text labels.
- Preprocessing: RGB for YOLO; grayscale 128x128 for autoencoder.
- Verified limitation: the local test release has zero `crab_pot` instances.
- Verified limitation: `ghost_net` examples in this release are reported as synthetic.
- Known overlap: dataset filename timestamps overlap with SubPipeMini2 sonar streams.
- Runtime use: DRISHTI is the primary YOLO and autoencoder dataset.
- License: README reports CC-BY-SA-4.0 and requires attribution to DRISHTI/component sources; verify the upstream card before redistribution.

### AI4Shipwrecks

- Location: `datasets/AI4Shipwrecks/AI4Shipwrecks/`
- Modality: side-scan sonar grayscale images and binary masks.
- Verified counts: 141 train pairs, 120 test pairs, 25 `extras/terrain` pairs.
- Empty masks: 54 train, 46 test, and 25 terrain.
- Verification: masks contain only 0/1, dimensions match images, zero identical train/test hashes, and zero train/test stem overlap.
- Three undersized training scans are below 256x256 on at least one dimension and are excluded by default U-Net training.
- Runtime use: U-Net training/evaluation and U-Net UI inference.
- Training status: a real 20-epoch checkpoint exists.
- Rights: no README/license/citation was found in the local audit, so redistribution rights are unverified.

### SubPipeMini

- Location: `datasets/SubPipeMini/SubPipeMini/DATA`
- Modality: 900 kHz HF sonar, 455 kHz LF sonar, GoPro Cam0, and `EstimatedState.csv`.
- Verified manifest: 539 HF and 539 LF sonar images; 16,170 sensor CSV rows.
- Annotation formats: YOLO `.txt`, COCO JSON, and camera segmentation labels.
- HF/LF are considered separate sonar streams.
- `Segmentation/` was verified to contain camera Cam0 data, not sonar: 647 masks, 2704x1520, pixel values 0/38, zero matches to HF/LF.
- Runtime use: HF/LF pair browsing, nearest-timestamp AUV telemetry, and trajectory Isolation Forest.
- It is not used for U-Net training.

### SubPipeMini2

- Location: `datasets/SubPipeMini2/SubPipeMiniSSS/DATA`
- Modality: same HF/LF sonar plus navigation state.
- Verified manifest: 1,011 HF images, 1,055 LF images, 16,200 sensor rows.
- 108 HF filenames have `.bpm` suffixes.
- Verified timestamp overlap with DRISHTI: 847 HF stems and 878 LF stems.
- Runtime use: paired HF/LF and telemetry exploration.
- Leakage risk: keep SubPipeMini2 separate from DRISHTI sonar evaluation.

### SeaClear Marine Debris

- Location: `datasets/Seaclear Marine Debris Dataset/`
- Modality: underwater RGB camera.
- Verified counts: 8,610 COCO images and 31,555 annotations.
- Location-disjoint splits: train 3,891, val 1,278, test 3,441.
- Train sites: Bistrina and Slano.
- Validation sites: Lokrum and Jakljan.
- Test site: Marseille.
- 40 fine COCO categories are mapped to `debris`, `animal`, `plant`, `rov`, and `unknown`.
- Marseille test has `debris` and `rov` supergroup annotations only; no tested `animal`/`plant` labels are present.
- Runtime use: camera YOLO, crop classifiers, and DeepLabV3+.

### SeaClear2.0

- Location: `datasets/sc2_marseilles_udod/sc2_marseilles_udod/`
- Modality: paired underwater camera and sonar.
- Verified counts: 500 camera images, 513 sonar images, 491 paired stems.
- Camera/sonar-only counts: 9 camera-only and 22 sonar-only.
- Camera labels use IDs 1, 2, 3; sonar labels use ID 0.
- No local `classes.yaml` establishes a shared upstream mapping.
- 494 camera boxes are edge-clamped and no invalid camera boxes remain in the audited valid set.
- One sonar line contains a zero-width box and is dropped.
- Runtime use: paired observation explorer and per-filename stem matching; there is no learned fusion model.

### NOAA RB1601

- Location: `datasets/KingmanPalmyra_line_411.xyz.mb162` and `datasets/RB1601_Multibeam.xml`
- Modality: multibeam bathymetry point cloud and FGDC/ISO XML metadata.
- Verified format: whitespace-delimited three-column `lon lat depth_m`.
- The implementation labels the XYZ CRS as provisional EPSG:4326 and vertical datum as instantaneous sea level; the XML should be reviewed for authoritative survey metadata.
- Runtime use: real 3D terrain gridding and optional custom XYZ upload.
- Detections are never overlaid because no geographic relation was established to sonar or camera scenes.

## 6. Dataset Compatibility and Separation

Datasets must not be combined simply because they contain marine objects or sonar/camera imagery:

- DRISHTI is tiled/object-annotation sonar data.
- AI4Shipwrecks is binary-mask shipwreck segmentation data.
- SubPipeMini/2 are separate HF/LF sonar and navigation streams.
- SubPipe camera segmentation is camera Cam0 data and must not train sonar U-Net.
- SeaClear is camera RGB and COCO polygons/boxes.
- SeaClear2.0 pair labels use separate sensor taxonomies and lack a verified mapping.
- NOAA is geographic bathymetry and cannot receive source-pixel detection overlays.

The SeaClear splits are site-disjoint. The DRISHTI and SubPipe timestamp overlap is specifically documented and should be treated as a leakage risk.

## 7. Algorithm and Model Inventory

| Component | Dataset | Implementation | Artifact | Status |
|---|---|---|---|---|
| Image modality classifier | DRISHTI sonar + SeaClear camera; SeaClear2.0 held-out external test | `src/modality_detection.py`, `src/train_modality_classifier.py` | `models/modality_classifier.pth` | Trained ResNet-18 with confidence-based abstention; metrics are in `results/evaluations/modality_classifier_eval.json`; perfect split scores require independent review and do not establish reliability on other domains |
| Sonar YOLOv8 | DRISHTI | `app.py`, `src/inference.py`, Ultralytics | `models/yolov8_best.pt` | Integrated, trained; current hash-matched evaluation is documented in README.md; test split has prior diagnostic use |
| Sonar autoencoder | DRISHTI | `src/models/autoencoder.py`, `src/inference.py` | `models/sonar_autoencoder_v2_20261208.pth` | Integrated, trained; provisional threshold is hash-matched |
| Shipwreck U-Net | AI4Shipwrecks | `src/models/unet.py`, `src/segmentation.py` | `models/shipwreck_unet.pth` | Integrated and trained; weak held-out precision |
| Camera YOLOv8n | SeaClear | `scripts/train_camera_yolo.py`, `ui/multimodal_views.py` | `models/seaclear_camera_yolo.pt` | Integrated exploratory; 5 epochs, weak validation |
| Camera DeepLabV3+ | SeaClear | `src/train_camera_deeplab.py` | `models/camera_deeplabv3.pth` | Integrated exploratory; weak segmentation |
| ResNet18 classifier | SeaClear crops | `src/train_camera_classifier.py` | `models/camera_resnet18.pth` | Integrated exploratory; validation F1 weak |
| EfficientNet-B0 classifier | SeaClear crops | `src/train_camera_classifier.py` | `models/camera_efficientnet_b0.pth` | Integrated exploratory; limited validation |
| CLAHE | Active image | `src/sonar_processing.py` | Stateless | Integrated enhancement of a copy |
| Simple Isolation Forest | SubPipe telemetry | `src/sensor_fusion.py` | Stateless | Integrated; no training/evaluation artifact |
| SeaClear2.0 pairing | SeaClear2.0 | `src/sensor_fusion.py` | Stateless | Implemented pairing, no learned fusion |
| SubPipe timestamp sync | SubPipe Mini/2 | `src/sonar_processing.py`, `src/sensor_fusion.py` | Stateless | Implemented nearest match |
| NOAA bathymetry | RB1601 | `src/bathymetry.py` | `datasets/...` | Integrated real terrain reconstruction |
| 3D sonar twin | Active source/YOLO | `ui/sonar_visualization.py` | Stateless | Illustrative, not geographic/bathymetric |

## 8. Model Architecture and Technical Details

### Image modality classifier

| Property | Implementation |
|---|---|
| Architecture | ImageNet-initialized ResNet-18 with a fine-tuned 2-output fully connected layer and final residual stage |
| Labels | `Sonar`, `Underwater camera`; `Unknown / Uncertain` is an abstention outcome, not a trained class |
| Training source | DRISHTI official train split (3,875) plus SeaClear location-disjoint train split (3,891); total 7,766 training images |
| Validation source | DRISHTI val (630) plus SeaClear val (1,278); total 1,908 images; used for temperature scaling and confidence-threshold selection |
| Held-out test | DRISHTI test (700) plus SeaClear Marseille test (3,441); total 4,141 images |
| External test | SeaClear2.0, 500 camera and 513 sonar images; excluded from training and threshold calibration |
| Input | Staged RGB conversion, resize shorter side to 256 px, center crop 224 × 224, ImageNet normalization |
| Classifier output | Two softmax modality scores; image type only, not object detections |
| Abstention | Uses a validation-derived minimum confidence threshold; below it, the application requires operator confirmation |
| Unknown behavior | Not an OOD detector or trained unknown class; a confident error on unseen domains remains possible |
| Training/evaluation commands | Train: `python -m src.train_modality_classifier --epochs 5 --batch-size 16`; reevaluate/recalibrate saved checkpoint: `python -m src.train_modality_classifier --evaluate-only --batch-size 16 --workers 1` |
| Artifacts | `models/modality_classifier.pth`; `results/evaluations/modality_classifier_eval.json` |
| Reliability | Validation, held-out test, and external test were evaluated; generalization to unrepresented sensors and survey pipelines remains unverified |

The training split uses dataset labels/split metadata, never uploaded-image filenames or color-channel count. The confidence value is the temperature-scaled maximum softmax score calibrated on validation; it is not an object confidence or guaranteed probability of correctness.

### Sonar YOLOv8

- Implementation: Ultralytics `YOLO` in `app.py` and `src/inference.py`.
- Input: PIL RGB image, internally 640px, runtime NMS IoU 0.50.
- Output: class ID/name, confidence, source-image `xyxy`, annotated PNG.
- Configured classes: five DRISHTI classes.
- Checkpoint: `models/yolov8_best.pt`.
- Model artifact SHA-256: `E09286D2EF11B3019BA940295C0B0DF1CFCDC470456D896E86870B0DD70B0B4A`.
- Evaluation: saved report checkpoint hash is `3D02BE...` and the currently configured model hash differs.
- Status: real checkpoint is loaded; current test metrics are not verified to describe this artifact.

### Sonar autoencoder

- Architecture: `src/models/autoencoder.py`.
- Encoder: 1 -> 16 -> 32 -> 64 -> 128 convolution channels with 2x2 max pools.
- Bottleneck: 128x8x8 for 128x128 input.
- Decoder: four transposed convolutions, ReLU except Sigmoid output.
- Input: RGB converted to grayscale, resized to 128x128, ToTensor normalized by PIL/torchvision conventions.
- Output: 128x128 reconstruction, scalar MSE, absolute error tensor.
- Runtime checkpoint: `models/sonar_autoencoder_v2_20261208.pth`. Historical checkpoint: `models/sonar_autoencoder.pth`.
- Model artifact SHA-256: `307E3CCC0C5EA3490D168C10BE2B08AD9EED40F4221F518F398E24F239C32F47`.
- Runtime threshold: `0.020408369880169624`, provisional 95th percentile of 630 DRISHTI validation MSE values; see `results/autoencoder/anomaly_threshold_runtime_20261208.json`. Historical threshold `0.01457054503262043` belongs to a different checkpoint.
- Status: real checkpoint and evaluation; no ground-truth anomaly labels.

### AI4Shipwrecks U-Net

- Architecture: 1-channel, five-level grayscale U-Net, default 16 base channels.
- Training: 256x256 random/mask-aware crops, 50% foreground-crop sampling, BCE + Dice loss.
- Training set: official 138 eligible train images after excluding three undersized images.
- No internal validation split; test is reserved.
- Inference: overlapping 256x256 sliding tiles, default 64 overlap, sigmoid scores averaged by overlap counts.
- Output: full-resolution scores and thresholded binary mask.
- Checkpoint: `models/shipwreck_unet.pth`, SHA-256 `CB400BC31C5DA4EC5155DFFB06868164459561D726481219CCA8DF512684D899`.
- Status: real trained checkpoint.

### Camera YOLOv8n

- Architecture: YOLOv8n.
- Dataset: 40 fine SeaClear categories from derived location-disjoint split.
- Training: saved report records 5 epochs.
- Input/runtime: 640px RGB.
- Checkpoint: `models/seaclear_camera_yolo.pt`.
- Status: real checkpoint and saved metrics.
- Caveat: results are weak and running the model on sonar tiles is explicitly exploratory.

### DeepLabV3+

- Architecture: DeepLabV3+ with MobileNetV3-Large backbone.
- Classes: background, debris, animal, plant, ROV.
- Input: resized 288x512 RGB, normalized with ImageNet mean/std.
- Checkpoint: `models/camera_deeplabv3.pth`.
- Saved training: 600 train images, 6 epochs.
- Status: real checkpoint and weak segmentation metrics.

### Camera classifiers

- ResNet18 and EfficientNet-B0.
- Classes: debris, animal, plant, ROV.
- Input: padded crops resized to 128x128, normalized with ImageNet values.
- Training: 5,000 selected train crops, 6 epochs, inverse-frequency weighted cross entropy, best validation-macro-F1 checkpoint.
- Evaluation: saved validation/test JSON files.
- Status: real checkpoints; validation performance is much lower than Marseille test in the saved reports because the test split lacks animal/plant classes.

### Isolation Forest

- Implemented as a 48-tree pure-NumPy isolation forest in normal use.
- Features: depth, altitude, z-coordinate.
- Default UI outlier threshold: score greater than 0.62.
- It is an unsupervised telemetry visualization, not a calibrated fault detector.

## 9. Training Pipelines

| Pipeline | Command | Training behavior | Verified status |
|---|---|---|---|
| Image modality | Train: `python -m src.train_modality_classifier --epochs 5 --batch-size 16`; evaluate: `python -m src.train_modality_classifier --evaluate-only --batch-size 16 --workers 1` | Fine-tunes ResNet18 layer4 and classifier from ImageNet weights; fits temperature and abstention cutoff on validation; evaluates held-out DRISHTI/SeaClear and external SeaClear2.0 | Separate from object models; current outcomes and measured metrics are in `results/evaluations/modality_classifier_eval.json` |
| YOLO DRISHTI | `python scripts/train_yolo.py` | Ultralytics YOLOv8, inspect script for exact options | Script exists; no reproducible provenance for current checkpoint |
| Autoencoder | `python -m src.train_autoencoder` | 10 epochs/default, MSE, best validation or training loss | Script exists; current checkpoint provenance is incomplete |
| U-Net | `python -m src.train_unet --epochs 20 --batch-size 4` | Refuses overwrite, train split only | Executed for saved checkpoint, 20 epochs, 138 images |
| Camera YOLO | `python scripts/train_camera_yolo.py --epochs 10` | Creates derived split once, trains YOLOv8n | Script exists; saved report records 5 epochs |
| DeepLab | `python -m src.train_camera_deeplab` | Location-disjoint camera segmentation | Script exists; saved report records 6 epochs |
| Camera classifiers | `python -m src.train_camera_classifier --arch resnet18` and efficientnet variant | Crop classification | Scripts exist; saved reports record 6 epochs |
| Calibration | `python -m src.calibrate_anomaly` | 95th percentile validation MSE | Script exists |

Training scripts generally refuse to overwrite existing outputs or checkpoints.

## 10. Inference Pipelines

### Automatic modality and algorithm-routed batch workflow

1. Upload sonar and/or underwater-camera images, folders, or ZIP archives.
2. Stage in OS temporary directory `marinescanai_batch_*`.
3. Reject unsupported/oversized/corrupt candidates.
4. SHA-256 exact deduplicate.
5. Run the independent ResNet-18 modality classifier once per staged image. It uses visual features, not filename or grayscale/RGB checks. Persist predicted class, temperature-scaled confidence, classifier status, and errors.
6. If prediction is Unknown / Uncertain, require manual modality selection. Operators may also override a confident prediction.
7. Offer only compatible algorithms for the selected modality and require selecting at least one per image. Changing modality clears prior algorithm selections.
8. Run only the explicitly selected compatible models. The shipwreck U-Net remains a separate task-specific workflow; pairing/telemetry needs verified identifiers, and bathymetry uses separate NOAA data.
9. Save modality-specific temporary model outputs and per-model status.
10. Persist predicted and selected modality, confidence, override, selected algorithms, model statuses, applicable output paths, and scan record if database saving succeeds.
11. Open queue. It displays stored outputs only; it does not start inference when the selected image or a tab changes. Successfully executed models are green; unselected, unavailable, incompatible, and failed statuses are red. Save the human decision separately.

Automatic classification is a supervised image-modality task, not object recognition. Unknown / Uncertain is confidence-based abstention rather than a trained third class, and does not guarantee OOD detection. The held-out metrics in `results/evaluations/modality_classifier_eval.json` apply only to DRISHTI, SeaClear, and the specified SeaClear2.0 sample. Camera model outputs remain experimental and should not be treated as confirmed findings.

### Model loading startup behavior

The application loads required YOLO, autoencoder, and threshold artifacts at startup. If any baseline artifact fails to load, it reports the failure and calls `st.stop()`. The modality classifier loads when a batch is created; a missing/invalid classifier leaves images Unknown / Uncertain and requires manual modality selection rather than running a guessed route. The optional U-Net and camera model pages handle missing artifacts individually. The code defines a YOLO fallback constant, but normal startup uses only `models/yolov8_best.pt`, not the fallback.

### Independent failure handling

Sonar YOLO and autoencoder calls are separated by try/except blocks. Camera model failures are tracked independently by model, and a failure does not fabricate another output. The queue reads saved outputs rather than rerunning models. Persistence failures are captured separately in batch records.

## 11. Model Performance and Evaluation

### Image modality classifier

Saved report: `results/evaluations/modality_classifier_eval.json`; checkpoint: `models/modality_classifier.pth`; trained for five epochs on CUDA. Confidence threshold selected on validation must be read from the report. The evaluation uses DRISHTI train/validation/test splits for sonar, SeaClear site-disjoint train/validation/test splits for camera, and the separate SeaClear2.0 set as external data.

| Evaluation split | Samples | Accuracy | Sonar F1 | Camera F1 | Accepted coverage | Accepted accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 1,908 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Held-out test | 4,141 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SeaClear2.0 external | 1,013 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

The validation-derived confidence threshold is 0.55. No validation, held-out, or external test samples were marked uncertain at that threshold, so abstention has not yet been observed on these evaluation sets. These perfect results are unusually strong and should be treated cautiously. They establish performance only on the specified image collections and current split construction, not on arbitrary field imagery, new sensors, or processing pipelines. The Unknown / Uncertain outcome is confidence-based abstention, not a trained unknown class or general out-of-distribution detector. Manual override remains required when operators believe a classification is wrong. The modality prediction says nothing about object identity or hazard presence.

### DRISHTI sonar YOLO

Saved file: `results/evaluations/final_20261105/yolo_evaluation.json`

| Metric | 700-image test result |
|---|---:|
| Precision | 0.712285 |
| Recall | 0.662486 |
| mAP@50 | 0.655956 |
| mAP@50-95 | 0.524320 |

Configuration: confidence 0.001, NMS IoU 0.70 for metric curves, batch 4, workers 0, CUDA in the saved run.

| Class | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| crab_pot | 0 | null | null | null | null |
| submarine_pipeline | 174 | 0.984153 | 0.988506 | 0.990728 | 0.802296 |
| shipwreck | 525 | 0.463622 | 0.380952 | 0.379860 | 0.206190 |
| ghost_net | 120 | 0.993161 | 1.000000 | 0.995000 | 0.972168 |
| mine_cylinder | 82 | 0.408204 | 0.280488 | 0.258237 | 0.116626 |

Critical mismatch: report checkpoint hash `3D02BE382D82F6E29CBF456D2BCA6A9BD1A06D06D26AEC8425266FD8CCA8E6D8`; current `models/yolov8_best.pt` hash is `E09286D2EF11B3019BA940295C0B0DF1CFCDC470456D896E86870B0DD70B0B4A`. Therefore, the metrics are historical and do not verify current performance.

A separate NMS diagnostic on 23 shipwreck test images compared IoU 0.70 and 0.50 at confidence 0.25:

- IoU 0.70: 35 detections, 18 ground-truth matches.
- IoU 0.50: 32 detections, 18 ground-truth matches.
- Duplicate hits on a matched ground-truth object: 1 to 0.

This is a targeted subset diagnostic, not a general NMS optimization.

### DRISHTI autoencoder

Saved on 630-image validation split:

| Metric | Value |
|---|---:|
| Mean MSE | 0.006298663679947259 |
| Median MSE | 0.005385626340284944 |
| Std MSE | 0.004364572268868009 |
| 95th percentile | 0.01457054503262043 |
| 99th percentile | 0.018229662477970136 |
| Images above threshold | 32 |
| Images at/below threshold | 598 |

No ground-truth anomaly labels exist, so accuracy, precision, recall, F1, and anomaly AUC are not available.

### AI4Shipwrecks U-Net

Saved held-out test: 120 images, threshold 0.50:

| Metric | Aggregate |
|---|---:|
| Precision | 0.043013 |
| Recall | 0.655393 |
| Dice | 0.080727 |
| IoU | 0.042061 |

Mean per-image precision/recall/Dice/IoU are 0.146318/0.799244/0.185668/0.126212.

46 ground-truth masks are empty and 74 contain foreground. The low precision indicates severe over-segmentation and/or threshold calibration issues. It must not be treated as field-ready segmentation.

### Camera YOLO

Saved 5-epoch report:

| Split | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| Lokrum/Jakljan val | 0.236046 | 0.066419 | 0.046520 | 0.027986 |
| Marseille test | 0.599486 | 0.254628 | 0.304496 | 0.212665 |

### Camera DeepLab

| Split | Mean IoU | Mean Dice |
|---|---:|---:|
| Validation | 0.239997 | 0.279493 |
| Test | 0.343315 | 0.378447 |

Per-class results show very low or zero IoU/Dice for animal, plant, and ROV in the test/validation mixes. Background dominates the test metric.

### ResNet18

| Split | Accuracy | Macro F1 |
|---|---:|---:|
| Validation Lokrum/Jakljan | 0.5880 | 0.353256 |
| Test Marseille | 0.9224 | 0.974344 |

The test result is misleading as a four-class classifier because Marseille has only debris/ROV support. It contains no animal/plant test support.

### EfficientNet-B0

| Split | Accuracy | Macro F1 |
|---|---:|---:|
| Validation Lokrum/Jakljan | 0.6436 | 0.395024 |
| Test Marseille | 0.9596 | 0.968706 |

Again, the test split lacks animal/plant support. The validation results are the only saved four-class validation.

## 12. Complete Application Pages

| Page | Implemented behavior | Status |
|---|---|---|
| Dashboard | Hero, workflow summary, navigation | Implemented |
| Batch Analysis | Upload/folder/ZIP, batches, thresholds, chunk processing, exports | Implemented and tested |
| Inspection Queue | Priority table, eight detail tabs, SQLite review | Implemented and tested |
| Experimental Shipwreck Segmentation | U-Net upload or active queue reuse, threshold, mask/overlay download | Implemented; checkpoint present, weak metrics |
| Underwater Camera Models | Camera YOLO, DeepLab, ResNet18, EfficientNet-B0 | Implemented; exploratory on sonar |
| Sensor Fusion | CLAHE, SeaClear2.0 pairs, SubPipe pairs/telemetry, Isolation Forest | Implemented; no learned fusion |
| NOAA Bathymetry Viewer | NOAA XYZ/XML or custom point cloud, grid/interpolation, optional points; standalone survey data are not aligned to queue images | Implemented |
| Inspection History | Search/filter, reopen, review, delete record | Implemented |
| Detection Analytics | Descriptive metrics for active session batch | Implemented |
| Model Evaluation | Saved historical YOLO/autoencoder metrics and plots | Implemented; no retraining |
| Settings / Project Information | Artifact hashes, model status, limits, clear batch controls | Implemented |

`Image Inspection` and `Reconstruction Analysis` branches remain in `app.py` but are not in either active navigation tuple. They are legacy/reachable code paths only, not ordinary navigation.

## 13. End-to-End Application Workflow

```mermaid
sequenceDiagram
  participant User
  participant UI as Streamlit app
  participant Staging as Batch processing
  participant YOLO
  participant AE as Autoencoder
  participant DB as SQLite

  User->>UI: Upload files or ZIP
  UI->>Staging: stage_uploads()
  Staging-->>UI: validated records and staging notes
  User->>UI: Create batch / process
  UI->>YOLO: Independent predict()
  UI->>AE: Independent reconstruct()
  YOLO-->>UI: detections and errors
  AE-->>UI: MSE, reconstruction, error map
  UI->>Staging: review_category() and priority
  UI->>DB: upsert_scan()
  DB-->>UI: persistent scan ID/artifacts
  User->>UI: Inspect queue
  UI-->>User: evidence tabs
  User->>UI: Confirm/reject/uncertain and notes
  UI->>DB: update_review()
```

Startup loads baseline YOLO, autoencoder, and threshold. Evaluation JSON is loaded for the Model Evaluation page. The application has no API server or external model service.

## 14. Inspection Queue and Human Review

Priority is determined in `inspection_priority_signals()`:

| Signal | Rule |
|---|---|
| High YOLO confidence | Every detection >= 0.75 |
| Medium YOLO confidence | Detections but none below 0.50 and not all >= 0.75 |
| Low YOLO confidence | Any detection < 0.50 |
| No detection | Zero detections |
| High error | MSE > threshold |
| Medium error | MSE >= 0.5 x threshold |
| Normal error | MSE below 0.5 x threshold |

Review categories:

- `Processing Failed`: model/image/persistence or output failure where it changes processing status.
- `Review First`: at least one detection and MSE above threshold.
- `Review`: no detections, low-confidence detection, high MSE, or missing threshold.
- `No Model Flag`: no configured trigger was raised.

Human statuses: `Unreviewed`, `Confirmed`, `Rejected`, `Uncertain`.

The UI explicitly states these are evidence and review guidance, not safety conclusions or probabilities.

## 15. Database Architecture

Technology: SQLite through `src/database.py`.

Default path: `marinescanai.db`; override with `MARINESCANAI_DB`.

`projects` columns:

- `id`, `name`, `description`, `created_at`, `updated_at`.

`scans` columns:

- `id`, `project_id`, `filename`, `sha256`, `size_bytes`, `scanned_at`;
- `yolo_conf`, `mse_threshold`, `detection_count`, `detections`, `mse`;
- `review_category`, `review_status`, `reviewer_notes`;
- `annotated_path`, `heatmap_path`, `original_path`, `reconstruction_path`, `error_map_path`;
- `model_hashes`, `modality`, `predicted_modality`, `modality_confidence`, `modality_override`;
- `selected_models`, `classification_error`, `model_status`, `camera_outputs`, and camera/U-Net artifact references.

`detections`, `model_hashes`, `selected_models`, `model_status`, and `camera_outputs` are JSON text. `scans.sha256 + project_id` is used for upsert; repeated identical scans update the existing record rather than inserting a duplicate. Deleting a scan removes the database row and applies the artifact cleanup policy described in `src/database.py`.

Initialization enables WAL, foreign keys, and `check_same_thread=False`. Migration adds missing artifact, camera, U-Net, and modality-classification fields to existing tables.

No backup, replication, authentication, or server-side multi-user service is implemented.

## 16. Storage and Artifact Management

Staged images and per-image output files live in temporary OS directories named `marinescanai_batch_*`. Successful scan artifacts are copied to `results/inspection_history/<sha256>/`:

- `original...`
- `annotated_detection.png`
- `reconstruction.png`
- `reconstruction_error_heatmap.png`
- `reconstruction_error.npy`

Batch clearing removes the temporary workspace. It does not delete SQLite/history records or saved history artifacts.

History deletion removes only the SQLite row. The saved files remain on disk.

The `.gitignore` excludes local datasets, model files, databases, inspection history, and generated runs, with allowlisted baseline checkpoints and required evaluation JSON.

## 17. Sensor Intelligence

### CLAHE

`apply_clahe_to_sonar()` converts to grayscale and applies OpenCV CLAHE with clip limit 2.0 and 8x8 tiles. It operates on a copy and does not alter original or model inputs.

### SeaClear2.0

`load_seaclear2_paired_observations()` intersects filename stems and validates normalized YOLO boxes. It reports detection agreement categories. It does not infer a common class taxonomy or learn correspondence.

### SubPipe

`find_subpipe_hf_lf_pairs()` intersects identical stems, with a limit of 200 in utility code and 120 in the UI. `match_sonar_timestamp_to_state()` finds the nearest timestamp and the UI uses a 2-second limit.

### Isolation Forest

The NumPy implementation builds random feature-split trees and computes bounded scores. It uses depth, altitude, and z telemetry and is not validated against annotated fault data.

## 18. Camera-Sonar Integration

No integrated inference fusion exists. Camera and sonar assets remain separate:

- camera models classify or segment only SeaClear data;
- side-scan YOLO and autoencoder run on sonar/batch imagery;
- SeaClear2.0 pairs synchronized labels only for observation exploration;
- SubPipe HF/LF pairs use side-scan streams but do not feed them into the sonar YOLO.

The Camera Inspection UI explicitly warns that running camera models on side-scan sonar tiles is exploratory. There is no transfer calibration or confidence remapping.

## 19. 3D Visualization and Bathymetry

### Illustrative 3D sonar

`ui/sonar_visualization.py` creates:

- normalized source-intensity surface;
- edge-preserving smoothing;
- source-image pixel-space detection geometry;
- simulated shipwreck/ghost-net meshes;
- separate error heatmap.

It does not infer real depth or geographic coordinates.

### Bathymetry

`src/bathymetry.py`:

- loads Nx3 XYZ soundings;
- validates longitude/latitude/range and finiteness;
- bins soundings into a regular lon/lat grid;
- averages duplicate cells;
- optionally fills missing adjacent cells for a bounded number of passes.

The UI renders real measured NOAA points and interpolated surface cells separately. The implementation marks coverage and interpolation in the figure/bathymetry helper.

## 20. Security and Validation

Verified protections:

- `PurePosixPath` and parent-component ZIP checks.
- Windows drive-prefix rejection in ZIP member names.
- Supported suffix whitelist.
- 25 MiB per-image limit.
- 40 million pixel limit.
- 1,000 candidate image limit.
- 512 MiB expanded batch limit.
- 200 MiB selected upload limit.
- Exact duplicate removal by SHA-256.
- PIL validation and pixel dimensions.
- Non-finite and negative confidence/MSE/threshold checks.
- SQLite parameterized queries.
- WAL and foreign-key enforcement.
- Checkpoint and evaluation JSON existence checks.
- Training/evaluation scripts refuse to overwrite existing outputs.

Missing or limited protections:

- no application authentication or authorization;
- no secret system; `.streamlit/secrets.toml` and `.env` are ignored;
- no external shared database/object storage;
- no batch-file cleanup worker beyond explicit workspace clearing/app process behavior;
- no antivirus/malware scanning beyond image decoding and limits;
- no audit log for human decisions inside the database beyond timestamps/status/notes;
- no encryption at rest or secure deployment guidance.
- ZIP decompression is bounded by declared and streamed byte limits, but `zipfile.ZipInfo` entries are not otherwise extracted to disk.
- Folder uploads depend on browser/Streamlit behavior and are not an OS filesystem tree traversal API.

## 21. Testing and Test Coverage

The suite contains 15 Python test modules under `tests/`:

- batch processing
- bathymetry
- camera data
- configuration
- dashboard workflows
- database
- dataset manifests
- dataset QA
- download artifacts
- inference
- segmentation
- sensor fusion
- sonar processing
- sonar visualization
- UI theme

Actual execution: `python -m unittest discover -s tests -v`, with `MPLBACKEND=Agg` and a temporary YOLO config directory.

Phase 1 clean result: **107 tests discovered and passed**, 91.594 seconds, with no failures; this is a historical earlier run.

Latest full verification after automatic modality-classifier integration: **121 tests discovered and passed**, 135.958 seconds, using `MPLBACKEND=Agg`. This run completed with no test failures.

Coverage includes unit and integration-style checks for:

- staged upload limits and ZIP safety;
- supervised modality classification, mixed batches, low-confidence abstention, manual overrides, and compatible-model selection;
- independent model-failure categories;
- SQLite migration, CRUD, filters, cascade deletes;
- real checkpoint loading for YOLO and autoencoder;
- U-Net tile/dataset/evaluation methods;
- an end-to-end temporary U-Net training/evaluation test;
- SeaClear and bathymetry real/local sample tests when present;
- Streamlit AppTest workflows;
- Isolation Forest injected outlier behavior;
- CLAHE preservation;
- 3D selection and source-box behavior;
- design-system colors/CSS.

Tests are mixed: some load real local checkpoints/models and data, while others use temporary synthetic data or mocks. The suite does not establish field accuracy, calibration, or browser deployment availability.

## 22. Dependencies and Environment Setup

Verified pinned dependencies:

- matplotlib 3.11.2
- NumPy 2.4.6
- pandas 3.1.1
- opencv-python 5.0.0.93
- Pillow 12.3.0
- Plotly 6.3.0
- Streamlit 1.66.1
- PyTorch 2.14.1
- torchvision 0.29.1
- Ultralytics 8.4.185
- huggingface_hub 2.1.1

Python target: 3.11.9. Docker includes `libgl1` and `libglib2.0-0`.

Installation:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch CUDA wheel selection is host-specific. Docker installs CPU PyTorch.

Launch:

```powershell
python -m streamlit run app.py
```

## 23. Deployment Architecture

Docker:

```powershell
docker build -t marinescanai .
docker run --rm -p 8501:8501 `
  -v "${PWD}\models:/app/models:ro" `
  marinescanai
```

The Docker image copies source and required files but expects model files via mounted `models/`. CPU inference is used.

GitHub Actions runs Ubuntu with Python 3.11.9, installs CPU PyTorch, project requirements, and unittest discovery.

Streamlit Community Cloud-like deployment limitations:

- no authentication;
- SQLite local disk and inspection history are not durable across ephemeral restarts;
- shared deployment cannot be backed by the local database alone;
- camera/U-Net optional checkpoints must exist where expected;
- datasets are not required for baseline inference but are required for training/evaluation;
- model artifacts must be repository/deployment assets or mounts.

The artifact download helper can:

- stage DRISHTI via Hugging Face snapshot download;
- download external model files only with a supplied SHA-256;
- refuse destination overwrite.

No approved default model URL is configured.

## 24. Known Bugs and Limitations

1. Saved DRISHTI YOLO metrics do not verify the current checkpoint hash.
2. U-Net held-out precision is 0.043 and Dice/IoU are very low; not field-ready.
3. Camera test metrics are not four-class on Marseille because animal/plant are absent.
4. DeepLab segmentation remains weak and has no strong per-class performance.
5. Autoencoder is not anomaly classification: no anomaly ground truth exists.
6. The baseline app stops if required YOLO/autoencoder/threshold loading fails.
7. Normal startup uses only the primary YOLO path, despite a fallback constant in config.
8. Session batch state is temporary and not SQLite-persisted as a batch object.
9. SQLite and saved artifacts are host-local and not shared across users.
10. Image analysis result UI branches exist outside the navigation tuple.
11. History deletion intentionally preserves orphaned files.
12. No background batch worker or durable resume service exists.
13. There is no validation that camera or 3D visualizations are appropriate for sonar input beyond UI disclaimers.
14. The NOAA parser accepts WGS84 as provisional and does not verify an authoritative vertical datum.
15. There is no mosaicking or SLAM implementation.
16. Dataset license/right uncertainty remains for AI4Shipwrecks.
17. Prior audit text is historical and should not supersede this source-grounded report.

## 25. Incomplete or Experimental Features

- Camera AI on sonar imagery: integrated UI but explicitly exploratory.
- Sensor isolation/outlier scoring: implemented but unsupervised and unlabeled.
- Camera-sonar pairing: pair browser and agreement labels only, no fusion model.
- Bathymetry: real point-cloud reconstruction, but no relation to inspection detections.
- U-Net: real checkpoint and evaluation, but weak performance.
- 3D sonar twin: visualization only.
- Legacy `Image Inspection` and `Reconstruction Analysis`: code remains but are not navigable pages.
- Mosaicking, SLAM, and autonomous navigation: no implementation found.
- Calibration/uncertainty of detection confidence: no learned calibration.
- Production roles/audit trail: not implemented.

## 26. Reproduction Commands

### Install and launch

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Test

```powershell
$env:MPLBACKEND="Agg"
$env:YOLO_CONFIG_DIR="$env:TEMP\marinescanai_yolo"
python -m unittest discover -s tests -v
```

### Train and reevaluate the image-modality classifier

```powershell
python -m src.train_modality_classifier --epochs 5 --batch-size 16
python -m src.train_modality_classifier --evaluate-only --batch-size 16 --workers 1
```

### Download DRISHTI

```powershell
python scripts\download_artifacts.py --dataset-dir drishti_dataset
```

### Train/evaluate sonar

```powershell
python scripts\train_yolo.py
python -m src.train_autoencoder --output models\sonar_autoencoder.pth
python -m src.calibrate_anomaly
python src\evaluate_models.py --split test --output-dir results\evaluations\new_run
```

### Train/evaluate U-Net

```powershell
python scripts\dataset_audit\validate_ai4shipwrecks.py
python -m src.train_unet --epochs 20 --batch-size 4
python -m src.evaluate_unet --output results\evaluations\shipwreck_unet_test.json
```

### Train camera models

```powershell
python scripts\train_camera_yolo.py --epochs 10
python -m src.train_camera_deeplab --epochs 6
python -m src.train_camera_classifier --arch resnet18 --epochs 6
python -m src.train_camera_classifier --arch efficientnet_b0 --epochs 6
```

## 27. Current Implementation Status

**Stable/implemented demo components**

- Streamlit navigation and UI
- batch staging and processing
- baseline YOLO and autoencoder inference
- SQLite history/review
- exports and analytics
- real bathymetry parsing/grid
- sensor and camera exploration
- test suite

**Working but not field-ready**

- shipwreck U-Net
- camera YOLO/DeepLab/classifiers
- Isolation Forest trajectory outlier display
- saved historical model evaluation

**Not production-ready evidence**

- no calibrated anomaly model;
- no field-validated segmentation;
- no common camera/sonar/twin coordinate fusion;
- no shared durable multi-user database;
- no authentication or encrypted storage;
- no verified current YOLO checkpoint metrics.

## 28. Recommended Next Steps

1. Retrain or obtain a verifiable DRISHTI YOLO checkpoint, then regenerate the 700-image test report for that exact SHA-256.
2. Add site-disjoint train/validation/test leakage checks for DRISHTI and SubPipe overlap.
3. Improve U-Net data balance and add a validation split; reassess threshold and held-out metrics.
4. Reconcile camera model test metrics with full-class validation and avoid reporting Marseille-only test accuracy as four-class performance.
5. Obtain ground-truth anomaly labels if the autoencoder is to become an anomaly classifier.
6. Add an external persistent database/object store if history must survive deployment restarts.
7. Add authentication, role-based review, and immutable audit timestamps if used in a regulated workflow.
8. Add explicit checkpoint manifests with architecture, hash, training date, split, and license.
9. Move evaluation artifacts to a schema that clearly distinguishes historical and current models.
10. Remove or clearly label legacy image/reconstruction navigation branches.
11. Confirm AI4Shipwrecks redistribution rights before publishing weights or derived masks.
12. Add model calibration and field validation for any score presented as a probability or recommendation.
