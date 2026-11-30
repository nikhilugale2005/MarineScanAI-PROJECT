# MarineScanAI

MarineScanAI is a Streamlit demonstration for side-scan sonar imagery. It combines a YOLOv8 object detector with an independently evaluated convolutional autoencoder. The detector proposes labeled bounding boxes; the autoencoder reconstructs grayscale imagery and provides a provisional human-review signal based on reconstruction error. The autoencoder does **not** produce a debris probability or confirmed anomaly class.

## Features

- Detects the five configured classes: crab pot, submarine pipeline, shipwreck, ghost net, and mine cylinder.
- Displays class, confidence, and bounding-box coordinates with a confidence control.
- Reconstructs an uploaded image at 128 × 128 grayscale and reports mean squared error (MSE).
- Shows an absolute reconstruction-error heatmap with a color scale.
- Provides independent detection/reconstruction outputs and image downloads.
- Flags no-detection images, detections below 0.50 confidence, and reconstruction errors above a provisional threshold for human review.
- Stages single-image uploads, image folders, or ZIP archives into a temporary inspection queue with SHA-256 deduplication and upload limits.
- Supports resumable batch processing, independent model-failure reporting, `Confirmed`/`Rejected`/`Uncertain` review decisions persisted in SQLite, descriptive analytics, and CSV/JSON/ZIP exports.
- Includes a shared color-blind-aware class palette, light/dark themes, and a Presentation mode toggle for demonstrations.

The class colors are consistent across annotations and class-specific charts. Autoencoder reconstruction error remains a human-review signal, not a probability.

## Project architecture

![MarineScanAI project architecture](docs/project_architecture.png)

The inference paths remain independent: YOLOv8 uses NMS IoU `0.5`; the autoencoder uses MSE compared with the provisional threshold. Their scores are not combined.

## Evaluation

The 700-image test-split evaluation was saved on 2026-11-05. See [the evaluation report](docs/MODEL_EVALUATION.md) and the machine-readable outputs under `results/evaluations/final_20261105/`. The saved YOLO evaluation reports checkpoint SHA-256 `3d02be382d82f6e29cbf456d2bca6a9bd1a06d06d26aec8425266fd8cca8e6d8`; the current `models/yolov8_best.pt` hashes to `e09286d2ef11b3019ba940295c0b0df1cfcdc470456d896e86870b0dd70b0b4a`. Because these differ, the saved YOLO metrics are historical results and are not verified performance for the current checkpoint. The evaluation files have not been regenerated or changed.

| Metric | Test split |
|---|---:|
| Precision | 0.712285 |
| Recall | 0.662486 |
| mAP@50 | 0.655956 |
| mAP@50–95 | 0.524320 |

Per-class results and the confusion matrix are documented in the evaluation report. The evaluation excludes class `crab_pot` because the local test release contains no labeled instances for it. Metrics should be interpreted with the dataset caveats below.

For the known one-image benchmark `wreckR_ship-410_png.rf.5dc8d3d148e5bcce1a56eeede74ef4c6.jpg`, detections were `1` at each confidence setting `0.10`, `0.25`, and `0.40`, with confidence `0.7389630079`. On that image the autoencoder MSE was `0.005885398481041193`; the provisional review threshold was `0.01457054503262043`, so the image did not cross the cutoff.

The NMS comparison is limited to 23 labeled shipwreck test images: IoU `0.5` changed detections from 35 to 32, preserved 18 ground-truth matches, and reduced duplicate hits on a matched ground-truth object from 1 to 0. This is a targeted subset result, not a general performance claim.

The full 630-image autoencoder validation review measured mean MSE `0.006298663679947259`, median MSE `0.005385626340284944`, and 32 images above the provisional threshold. No ground-truth anomaly labels were available to calculate anomaly-detection accuracy.

## Dataset and attribution

The dataset is DRISHTI side-scan sonar tiles in YOLO format. The supplied split contains 3,875 training, 630 validation, and 700 test images. Its dataset card states **CC-BY-SA-4.0** and requires attribution to the DRISHTI project and the component data sources. `ghost_net` examples in this release are synthetic; `crab_pot` has no examples in the local release. Review the [DRISHTI dataset card](https://huggingface.co/datasets/rehan9599/drishti-sss) for full provenance, attribution, and caveats.

The dataset is not included in this repository. Download it from [the DRISHTI Hugging Face dataset](https://huggingface.co/datasets/rehan9599/drishti-sss) into `drishti_dataset/` or configure equivalent local train/val/test YOLO directories and update `drishti.yaml`. The artifact helper refuses to populate a non-empty dataset directory, so it will not overwrite local data. Preserve the dataset license, source credits, and share-alike terms when redistributing derivative data.

## Models and repository artifacts

- Primary YOLOv8 checkpoint: `models/yolov8_best.pt`. The application requires this path and does not silently fall back to another run.
- Autoencoder checkpoint: `models/sonar_autoencoder.pth`.
- Provisional threshold: `results/autoencoder/anomaly_threshold.json`.

The application requires both checkpoints and the threshold JSON. `.gitignore` explicitly includes the two files under `models/` and the required evaluation JSON files while excluding other model binaries. Confirm redistribution rights before publishing model weights or dataset-derived images. The dataset itself is excluded and is not needed for application inference; training and standalone evaluation scripts do require it.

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

Open the local address printed by Streamlit, go to **Batch Analysis**, upload one supported sonar image (or a folder/ZIP), set the YOLO confidence and provisional review threshold, create a batch, and process its images.

## Deploy on Streamlit Community Cloud

1. After reviewing the files and redistribution rights, push the application source, `requirements.txt`, `.streamlit/config.toml`, required assets, both model checkpoints, and the required threshold/evaluation JSON files to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and branch, set the app file to `app.py`, and select Python 3.11.
3. Deploy, then check the app logs and verify that both models and the required JSON files load. Cloud runs without CUDA, so inference uses CPU and may be slower than the local CUDA environment.
4. The saved YOLO metrics have a checkpoint-hash mismatch as documented above. Do not present them as evaluation of the currently configured YOLO checkpoint.

The app creates its SQLite database and saved inspection artifacts at runtime. Do not upload `marinescanai.db` or `results/inspection_history/`. Streamlit Community Cloud's local filesystem is ephemeral; database records and saved artifacts may be lost on restart or redeploy. Use an external persistent database and object storage if records must survive or be shared across instances.

## Session batch workflow

1. Open **Batch Analysis** and upload one supported sonar image, select a folder of images, upload one or more ZIP archives, or combine these inputs.
2. Set the YOLO confidence and provisional MSE review thresholds, then create a new batch. Upload fields clear after successful creation so the next batch starts with fresh inputs. Existing batches remain available; use the batch selector in Batch Analysis or Inspection Queue to switch between them. Exact SHA-256 duplicates within each batch are skipped. ZIP paths are never used as filesystem output paths.
3. Choose how many images to process in the selected batch or process all remaining images. Each image is analyzed by YOLO and the autoencoder independently.
4. Open **Inspection Queue** to inspect flagged and normal-queue results and save a `Confirmed`, `Rejected`, or `Uncertain` reviewer decision with notes.
5. Use **Detection Analytics** for descriptive summaries and download CSV, JSON, or selected-image ZIP outputs.

Limits are 1,000 candidate images, 512 MiB expanded content, 25 MiB and 40 million pixels per image, and 200 MiB total uploaded content. Streamlit also caps each uploaded file at 25 MiB in `.streamlit/config.toml`. ZIP exports are limited to 50 selected images and 100 MiB. Scan results and saved reviewer decisions persist in the local SQLite database; batch staging files are temporary, while saved scan images and model outputs are retained under `results/inspection_history/`. The queue's categories are deterministic review rules, not a combined model score, calibrated probability, or safety decision.

## Evaluate and test

The commands below do not train or modify checkpoints. A new output directory is required; the evaluator refuses to overwrite an existing one.

```powershell
python src\evaluate_models.py --split test --output-dir results\evaluations\my_test_run
python -m unittest discover -s tests -v
```

Full YOLO evaluation uses batch size 4 and zero data-loader workers. The autoencoder analysis evaluates all validation images by default and saves the error distribution and low/high-error examples. See [the user guide](docs/USER_GUIDE.md) and [the methodology](docs/METHODOLOGY.md).

## CPU Docker

The Docker image installs CPU PyTorch and excludes local datasets and model binaries from its build context. Mount the `models/` directory so both checkpoints are available at their configured paths:

```powershell
docker build -t marinescanai .
docker run --rm -p 8501:8501 `
  -v "${PWD}\models:/app/models:ro" `
  marinescanai
```

The threshold and saved evaluation JSON files are copied with the project results. The Docker image still requires the model volume at runtime; it does not download or select alternate checkpoints.

## Dataset QA utilities

Standalone checks and annotation visualizations are under `scripts\dataset_qa\`. They accept dataset paths as command-line options; for example:

```powershell
python scripts\dataset_qa\check_pairs.py --dataset-root drishti_dataset
python scripts\dataset_qa\validate_labels.py --dataset-root drishti_dataset
python scripts\dataset_qa\visualize_annotations.py --images-dir drishti_dataset\train\images --labels-dir drishti_dataset\train\labels --output-dir results\annotation_visualizations --limit 20
```

Annotation utilities refuse to overwrite existing output images.

## Repository housekeeping and decisions

The following artifacts/directories are not used as the app's configured inference checkpoints or as runtime code in this checkout: root `yolov8n.pt`, `weights\yolo26n.pt`, and the empty `data\`, `notebooks\`, `src\data\`, `src\evaluation\`, and `src\utils\` directories. They are left in place. A future cleanup could move the model files under `archive\` and remove or document empty directories, but any move/removal should be approved first.

No project software license is included. The DRISHTI dataset's CC-BY-SA-4.0 terms apply to that dataset; they do not determine the license for this project's code. Choose a project license before adding a `LICENSE` file.

## Screenshots and example visualizations

- [Reconstruction comparison example](results/autoencoder/wreckR_ship-410_png.rf.5dc8d3d148e5bcce1a56eeede74ef4c6_comparison.png)
- [Per-class detection performance](results/evaluations/final_20261105/per_class_performance.png)
- [Full test confusion matrix](results/evaluations/final_20261105/confusion_matrix.png)
- [Autoencoder error distribution](results/evaluations/final_20261105/autoencoder_error_distribution.png)

Capture a fresh dashboard screenshot after launching the app before using this repository in a presentation.

## Documentation

- [Project report](docs/PROJECT_REPORT.md)
- [Model evaluation](docs/MODEL_EVALUATION.md)
- [Methodology](docs/METHODOLOGY.md)
- [Limitations](docs/LIMITATIONS.md)
- [User guide](docs/USER_GUIDE.md)
- [Architecture explanation](docs/PROJECT_ARCHITECTURE.md)
- [Presentation outline and viva questions](docs/PRESENTATION_CONTENT.md)

## License and project status

The dataset license is CC-BY-SA-4.0. No project-code license has been selected in this checkout; add a suitable `LICENSE` file only after the project owner chooses one. No Git remote is configured, and no content has been pushed.

The worktree already tracks many historical generated prediction images under `runs/`; adding ignore patterns does not untrack those files. Review/untrack generated artifacts before the first public submission while preserving local files and existing Git history. See [GitHub preparation notes](docs/LIMITATIONS.md#repository-and-licensing-readiness).
