# MarineScanAI

MarineScanAI is a local-first Streamlit workspace for side-scan sonar imagery. Its existing workflow combines a YOLOv8 object detector with an independently evaluated convolutional autoencoder. A separate binary U-Net workflow supports AI4Shipwrecks sonar segmentation; its checkpoint must be trained locally before use. Model outputs remain separate human-review evidence, not combined risk scores.

## Features

- Provides a review-first sonar survey dashboard with grouped navigation and clearly separated model evidence.
- Detects the five configured classes: crab pot, submarine pipeline, shipwreck, ghost net, and mine cylinder.
- Provides a separate binary U-Net foreground segmentation workflow for AI4Shipwrecks sonar, with full-resolution tiled inference, mask/overlay downloads, and explicit human-review caveats.
- Displays class, confidence, and bounding-box coordinates with a confidence control.
- Reconstructs an uploaded image at 128 × 128 grayscale and reports mean squared error (MSE).
- Shows an absolute reconstruction-error heatmap with a color scale.
- Provides linked, interactive Plotly views: a sonar-intensity surface with real YOLO boxes, a separate autoencoder error heatmap, and an illustrative underwater twin with selectable detections.
- Provides independent detection/reconstruction outputs and image downloads.
- Flags no-detection images, detections below 0.50 confidence, and reconstruction errors above a provisional threshold for human review.
- Stages sonar and underwater-camera uploads, image folders, or ZIP archives into a temporary inspection queue with SHA-256 deduplication and upload limits.
- Automatically predicts each image's modality with a separate supervised ResNet-18 classifier; low-confidence predictions and classifier failures require manual confirmation. The modality classifier does not detect objects.
- Lets the operator override a modality prediction and explicitly select compatible models per image. Sonar YOLO/autoencoder and camera YOLO/DeepLabV3+/ResNet18/EfficientNet-B0 remain separate; unselected or cross-modality models do not run.
- Saves predicted and selected modality, classifier confidence, overrides, selected algorithms, model statuses, applicable outputs, and human decisions in SQLite. Decision changes record reviewer identity and UTC time. The queue marks processed, unselected, unavailable, and failed model sections; sensor pairing and NOAA bathymetry remain independent of arbitrary image uploads.
- Supports resumable batches, independent model-failure reporting, `Confirmed`/`Rejected`/`Uncertain` review decisions, descriptive analytics, and CSV/JSON/ZIP exports.
- Includes a shared color-blind-aware class palette, light/dark themes, and a Presentation mode toggle for demonstrations.

The class colors are consistent across annotations and class-specific charts. Autoencoder reconstruction error and U-Net output remain human-review signals, not probabilities.

## Project architecture

See [Project Info](PROJECT_INFO.md) for the current model boundaries, data flow, and operational caveats.

The inference paths remain independent: sonar YOLOv8 uses NMS IoU `0.5`; the sonar autoencoder uses MSE compared with a provisional threshold; the camera models operate on underwater RGB images. Their scores are not combined. The experimental AI4Shipwrecks U-Net remains a separate task-specific workflow and is not automatically run on every sonar batch image.

## Evaluation

The configured checkpoints were evaluated on the available DRISHTI split on 2026-12-08. Machine-readable outputs are under `results/evaluations/runtime_release_20261208_candidate/`. The YOLO report hash matches configured `models/yolov8_best.pt` (SHA-256 `e09286d2ef11b3019ba940295c0b0df1cfcdc470456d896e86870b0dd70b0b4a`). The test split has prior diagnostic use and is not an independent field holdout; these results are traceable but are not unbiased operational performance estimates.

| Metric | Test split |
|---|---:|
| Precision | 0.764096 |
| Recall | 0.706794 |
| mAP@50 | 0.721558 |
| mAP@50–95 | 0.551972 |

Per-class results and the confusion matrix are documented in the evaluation report. The evaluation excludes class `crab_pot` because the local test release contains no labeled instances for it. Metrics should be interpreted with the dataset caveats below.

The configured autoencoder is `models/sonar_autoencoder_v2_20261208.pth` (SHA-256 `bd9f9669208e7e3a5ee55225ad51cd3e81e9fb96db03aec2a824ca22ea2c1de2`). Its provisional 95th-percentile threshold was recalibrated on 630 validation images to `0.020408369880169624`; validation mean MSE was `0.0086421555`, with 32 images above the cutoff. There are no ground-truth anomaly labels, so this does not measure anomaly-detection accuracy. The older checkpoint and threshold are preserved as historical artifacts but are not the configured runtime pair.

The NMS comparison is limited to 23 labeled shipwreck test images: IoU `0.5` changed detections from 35 to 32, preserved 18 ground-truth matches, and reduced duplicate hits on a matched ground-truth object from 1 to 0. This is a targeted subset result, not a general performance claim.

The threshold marks reconstruction errors relative to this validation distribution; it is not a calibrated hazard probability or confirmed anomaly classification.

The repository contains a trained AI4Shipwrecks U-Net checkpoint and held-out test report. Saved aggregate performance is weak (precision 0.043013, Dice 0.080727, IoU 0.042061), so its masks should remain human-review evidence rather than field-ready shipwreck predictions.

## Dataset and attribution

The dataset is DRISHTI side-scan sonar tiles in YOLO format. The supplied split contains 3,875 training, 630 validation, and 700 test images. Its dataset card states **CC-BY-SA-4.0** and requires attribution to the DRISHTI project and the component data sources. `ghost_net` examples in this release are synthetic; `crab_pot` has no examples in the local release. Review the [DRISHTI dataset card](https://huggingface.co/datasets/rehan9599/drishti-sss) for full provenance, attribution, and caveats.

The retained AI4Shipwrecks dataset is under `datasets/AI4Shipwrecks/AI4Shipwrecks/`. Local validation found 141 paired training images and 120 paired test images with same-sized grayscale masks containing only values 0 and 1; four sampled overlays were visually consistent with foreground regions. Three undersized training scans (shorter than 256 pixels on one side) are excluded from default U-Net training; the 25 `extras/terrain` masks are empty and remain separate. No identical image hashes were found between train and test. This is not exhaustive annotation review, and no local license or citation file was found, so redistribution rights remain unverified. The [machine-readable validation report](dataset_audit_reports/AI4SHIPWRECKS_VALIDATION.json) records the complete measured findings. Run `python scripts\dataset_audit\validate_ai4shipwrecks.py` to repeat the read-only validation.

The DRISHTI dataset is not included in this repository. Download it from [the DRISHTI Hugging Face dataset](https://huggingface.co/datasets/rehan9599/drishti-sss) into `drishti_dataset/` or configure equivalent local train/val/test YOLO directories and update `drishti.yaml`. The artifact helper refuses to populate a non-empty dataset directory, so it will not overwrite local data. Preserve the dataset license, source credits, and share-alike terms when redistributing derivative data. The retained AI4Shipwrecks data is also local and its redistribution terms are unknown; do not publish it or derived weights until rights are confirmed.

## Models and repository artifacts

- Primary YOLOv8 checkpoint: `models/yolov8_best.pt`. The application requires this path and does not silently fall back to another run.
- Autoencoder checkpoint: `models/sonar_autoencoder_v2_20261208.pth`.
- Optional shipwreck U-Net checkpoint: `models/shipwreck_unet.pth` (created by the training command below).
- Provisional threshold: `results/autoencoder/anomaly_threshold_runtime_20261208.json`.

The deployed Batch Analysis and Underwater Camera Models workflows require these checkpoints: `models/modality_classifier.pth`, `models/seaclear_camera_yolo.pt`, `models/camera_deeplabv3.pth`, `models/camera_resnet18.pth`, and `models/camera_efficientnet_b0.pth`. `.gitignore` explicitly allows these files so they can be included in a private deployment. Keep the GitHub repository private while redistribution rights for their dataset-derived weights are unverified; do not publish them in a public repository without confirming those rights. If any checkpoint is absent from a deployment, that model cannot run and modality prediction falls back to manual selection.

The primary application requires the YOLO and autoencoder checkpoints plus the threshold JSON. `python scripts/operational_check.py` verifies required files and checkpoint/report provenance before use. The Shipwreck Segmentation page additionally requires the optional U-Net checkpoint. Model binaries are local artifacts; confirm redistribution rights before publishing weights or dataset-derived images.

## Installation

Use Python 3.11.9. The pinned project package versions are in `requirements.txt`; the recorded environment used PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, and Ultralytics 8.4.185. PyTorch's CUDA/CPU wheel is platform-specific: for CUDA, first select and install the compatible PyTorch and torchvision wheels for the host driver with the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). The requirements pin the public PyTorch/torchvision release versions, not a local CUDA build suffix.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For CUDA-enabled PyTorch, follow the selector above and install the compatible PyTorch packages in the environment. The dashboard automatically selects CUDA when available and otherwise runs on CPU.

### Download dataset and model artifacts

The helper uses the Hugging Face dataset repository declared in the local dataset card. It will not overwrite a non-empty destination:

```powershell
python scripts\download_artifacts.py --dataset-dir drishti_dataset
```

The project has no approved model download URL in this checkout. If the project owner provides one, the same helper can download the YOLO checkpoint only when an expected SHA-256 is supplied:

```powershell
python scripts\download_artifacts.py --skip-dataset --model-url <approved-url> --model-sha256 <64-character-sha256>
```

The destination defaults to the primary checkpoint path required by the app. Existing destination files are never overwritten. Do not use a model URL or checksum from an unverified source.

## Run the dashboard

From the repository root with the environment activated:

```powershell
python -m streamlit run app.py
```

Before a review session or deployment, run the read-only preflight. It checks the baseline artifacts, evaluation provenance, storage permissions, disk space, and any required OIDC settings:

```powershell
python scripts\operational_check.py
```

Open the local address printed by Streamlit, go to **Batch Analysis**, upload supported sonar and/or underwater-camera images (or a folder/ZIP), and create a batch. The app predicts each image's modality independently; confirm uncertain predictions or override any prediction, select compatible algorithms for each image, then process the batch.

### Train and evaluate image-modality classification

The modality classifier is separate from all object-recognition models. It is trained on DRISHTI sonar and location-disjoint SeaClear camera images, selects its abstention threshold using the validation split, and reports official held-out and SeaClear2.0 external test results. SeaClear2.0 is not used to fit the model or confidence threshold.

```powershell
python -m src.train_modality_classifier --epochs 5 --batch-size 16
```

The command writes `models/modality_classifier.pth` and `results/evaluations/modality_classifier_eval.json`. The classifier has two trained classes (Sonar and Underwater camera); **Unknown / Uncertain** is a confidence-based abstention, not a separately trained unknown class. Its score is not object confidence, and dataset metrics do not establish reliability on unseen sensors or processing pipelines. Manual confirmation and overrides remain available.

Current evaluation reports 100% accuracy on validation (1,908 images), held-out test (4,141), and external SeaClear2.0 (1,013). The validation-derived confidence threshold is 0.55; no evaluated images were marked uncertain. These unusually perfect results need independent review and do not establish generalization to arbitrary field imagery or unseen sensors. To reevaluate and recalibrate the existing checkpoint without retraining:

```powershell
python -m src.train_modality_classifier --evaluate-only --batch-size 16 --workers 1
```

### Train and evaluate shipwreck segmentation

The U-Net uses only the supplied AI4Shipwrecks `train` split. It samples 256 × 256 grayscale tiles, oversamples foreground-containing crops, and saves a new checkpoint without overwriting an existing file. The held-out `test` split is evaluated only by the separate evaluation command; there is no internal validation split.

```powershell
python scripts\dataset_audit\validate_ai4shipwrecks.py --output dataset_audit_reports\AI4SHIPWRECKS_VALIDATION.json
python -m src.train_unet --epochs 20 --batch-size 4
python -m src.evaluate_unet --output results\evaluations\shipwreck_unet_test.json
```

The evaluation reports thresholded binary-mask precision, recall, Dice, and IoU; it does not certify performance on other survey sites. U-Net scores are not calibrated probabilities. The segmentation page offers mask and overlay downloads but does not yet write segmentation decisions into the shared inspection-history database.

## Deploy on Streamlit Community Cloud

1. Keep the GitHub repository private until the dataset-derived model weights' redistribution rights are confirmed. Push the application source, `requirements.txt`, `.streamlit/config.toml`, required assets, baseline checkpoints, the five modality/camera checkpoints listed above, and the required threshold/evaluation JSON files. Include a trained U-Net checkpoint only if its dataset/model rights permit redistribution.
2. In Streamlit Community Cloud, create an app from that repository and branch, set the app file to `app.py`, and select Python 3.11.
3. Deploy, then check the app logs and verify that the baseline models and required JSON files load. The segmentation page needs its optional checkpoint. Cloud runs without CUDA, so inference uses CPU and may be slower than the local CUDA environment.
4. The saved YOLO metrics have a checkpoint-hash mismatch as documented above. Do not present them as evaluation of the currently configured YOLO checkpoint.

The app creates its SQLite database and saved inspection artifacts at runtime. Do not upload `marinescanai.db` or `results/inspection_history/`. Streamlit Community Cloud's local filesystem is ephemeral; database records and saved artifacts may be lost on restart or redeploy. Use an external persistent database and object storage if records must survive or be shared across instances.

## Session batch workflow

1. Open **Batch Analysis** and upload supported sonar and/or underwater-camera images, folders, or ZIP archives.
2. Create a batch; uploads are staged and exact SHA-256 duplicates within that batch are skipped. ZIP paths are not used as filesystem output paths.
3. Review the independently predicted modality and confidence for each image. Manually assign **Sonar** or **Underwater camera** to every Unknown / Uncertain image; override any incorrect prediction.
4. All compatible algorithms are selected automatically for each confirmed modality. Double-click an image's Algorithms cell to remove a model for that image. The task-specific experimental U-Net remains separate; sensor fusion requires a verified paired observation and is not run on arbitrary uploads.
5. Choose how many images to process or process all remaining images. The selected model outputs remain independent; choosing a modality does not imply the image contains any detected object.
6. Open **Inspection Queue**. The queue displays stored predictions, confidence, chosen modality, selected algorithms, and model outputs; switching tabs does not launch inference. Save `Confirmed`, `Rejected`, or `Uncertain` decisions with reviewer notes.
7. Use **Detection Analytics** for descriptive summaries and download CSV, JSON, or selected-image ZIP outputs.

Limits are 1,000 candidate images, 512 MiB expanded content, 25 MiB and 40 million pixels per image, and 200 MiB total uploaded content. Streamlit also caps each uploaded file at 25 MiB in `.streamlit/config.toml`. ZIP exports are limited to 50 selected images and 100 MiB. Scan results and saved reviewer decisions persist in the local SQLite database; batch staging files are temporary, while saved scan images and model outputs are retained under `results/inspection_history/`. The queue's categories are deterministic review rules, not a combined model score, calibrated probability, or safety decision.

The edge-preserving 3D sonar surface uses normalized image intensity as simulated height, not measured seabed elevation. The linked illustrative 3D scene textures a synthetic surface with the source sonar image and places simulated object shapes at actual YOLO bounding-box positions in source-image pixel coordinates. YOLO outputs only 2D classes, boxes, and confidence; the scene does not estimate object geometry, height, range, depth, or seabed elevation. A separate NOAA bathymetry page displays real soundings, but these are not registered to the selected sonar image. Selection highlights the same detection in both sonar views; rotation, zoom, and reset controls are available on the charts. Autoencoder reconstruction error remains a separate, aspect-preserving pixelwise review heatmap, not a predicted object class or probability.

## Evaluate and test

The commands below do not train or modify checkpoints. A new output directory is required; the evaluator refuses to overwrite an existing one.

```powershell
python src\evaluate_models.py --split test --output-dir results\evaluations\my_test_run
python -m unittest discover -s tests -v
```

Full YOLO evaluation uses batch size 4 and zero data-loader workers. The autoencoder analysis evaluates all validation images by default and saves the error distribution and low/high-error examples. See [Project Info](PROJECT_INFO.md) for architecture and known limitations.

## CPU Docker

The Docker image installs CPU PyTorch and excludes local datasets and model binaries from its build context. Mount the `models/` directory so the baseline checkpoints are available at their configured paths; the optional U-Net checkpoint is required only for its segmentation page:

```powershell
docker build -t marinescanai .
docker run --rm -p 127.0.0.1:8501:8501 `
  -v "${PWD}\models:/app/models:ro" `
  marinescanai
```

The threshold and saved evaluation JSON files are copied with the project results. The Docker image still requires the model volume at runtime; it does not download or select alternate checkpoints.

The local Docker command binds the app to this computer only. Do not publish the container port to a network without enabling the OIDC sign-in gate and configuring an authorized reviewer allowlist. See [Operations and deployment](docs/OPERATIONS.md).

## Dataset QA utilities

The all-dataset audit and AI4Shipwrecks pairing/mask validation are under `scripts\dataset_audit\`. The latter accepts an alternate extracted dataset root:

```powershell
python scripts\dataset_audit\validate_ai4shipwrecks.py --dataset-root datasets\AI4Shipwrecks\AI4Shipwrecks
```

Validation reports refuse to overwrite existing files.

## Repository housekeeping and decisions

The following artifacts/directories are not used as the app's configured inference checkpoints or as runtime code in this checkout: root `yolov8n.pt`, `weights\yolo26n.pt`, and the empty `data\`, `notebooks\`, `src\data\`, `src\evaluation\`, and `src\utils\` directories. They are left in place. A future cleanup could move the model files under `archive\` and remove or document empty directories, but any move/removal should be approved first.

No project software license is included. The DRISHTI dataset's CC-BY-SA-4.0 terms apply to that dataset; they do not determine the license for this project's code. Choose a project license before adding a `LICENSE` file.

## Screenshots and example visualizations

- [Reconstruction comparison example](results/autoencoder/wreckR_ship-410_png.rf.5dc8d3d148e5bcce1a56eeede74ef4c6_comparison.png)
- [Per-class detection performance](results/evaluations/runtime_release_20261208_candidate/per_class_performance.png)
- [Full test confusion matrix](results/evaluations/runtime_release_20261208_candidate/confusion_matrix.png)
- [Autoencoder error distribution](results/evaluations/runtime_release_20261208_candidate/autoencoder_error_distribution.png)

Capture a fresh dashboard screenshot after launching the app before using this repository in a presentation.

## Documentation

- [Project info for AI assistants](PROJECT_INFO.md)
- [Project context](PROJECT_CONTEXT.md)
- [Complete project audit](MARINESCANAI_COMPLETE_PROJECT_AUDIT.md)
- [Technical improvement report](MARINESCANAI_TECHNICAL_IMPROVEMENT_REPORT.md)

## License and project status

The DRISHTI dataset license is CC-BY-SA-4.0; the retained AI4Shipwrecks dataset's license is unknown in the local files. No project-code license has been selected in this checkout; add a suitable `LICENSE` file only after the project owner chooses one. No Git remote is configured, and no content has been pushed.

The worktree already tracks many historical generated prediction images under `runs/`; adding ignore patterns does not untrack those files. Review generated artifacts before the first public submission while preserving local files and existing Git history.
