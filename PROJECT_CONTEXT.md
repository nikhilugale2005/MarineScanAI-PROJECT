# MarineScanAI Project Context — Historical Snapshot

> **Superseded:** This snapshot predates the current U-Net workflow and later
> application changes. For current architecture, dataset findings, model
> boundaries, commands, limitations, and validation status, use
> [PROJECT_INFO.md](PROJECT_INFO.md). Do not treat details below as current
> where they differ from that file.

Updated 2026-12-01 after reviewing the current application, source modules, configuration, documentation, and tests. Treat ignored local data/model files and generated results as workspace-specific.

## 1. Project Summary

MarineScanAI is a local-first Streamlit application for human review of side-scan sonar imagery. It runs two independent model paths:

- **YOLOv8** detects configured objects and returns classes, confidence scores, source-image bounding boxes, and an annotated image.
- **A convolutional autoencoder** reconstructs grayscale 128 × 128 imagery and returns MSE plus a pixelwise absolute-error map.

The UI presents those signals separately. Queue priority and review categories are transparent rules; they are not combined model scores, probabilities, or safety conclusions. A human reviewer records the final decision.

The configured classes are `crab_pot`, `submarine_pipeline`, `shipwreck`, `ghost_net`, and `mine_cylinder`. The local DRISHTI dataset release has no labeled `crab_pot` examples; its `ghost_net` examples are synthetic.

## 2. Current Application

The main entry point is `app.py`. Streamlit executes its page logic at module scope; there is no separate API server. Navigation is grouped in the sidebar, with a Presentation mode that exposes a smaller page set.

| Page | Current purpose |
|---|---|
| Dashboard | Compact project landing page and navigation to batch work. |
| Batch Analysis | Upload individual images, folders, or ZIP archives; select a batch; set its YOLO/MSE thresholds; process, track, and export it. Upload, batch selection, thresholds, and creation share one compact responsive row; batch status and processing controls are condensed above the fixed-height image table, which scrolls internally and shows about five rows. |
| Inspection Queue | Scrollable, priority-ordered batch list and selected-scan detail. Detail sections include sonar image evidence, Sonar Visualizations, YOLO Detections, and Human Review. The NOAA bathymetry viewer shows a separate survey, not image-aligned depth. A scan opened from History is also displayed here, even if its batch is no longer active. |
| Inspection History | Persistent scan records with search/filtering, UTC date/time, review-status-colored image actions, and per-row deletion. Clicking an image opens it in Inspection Queue. Deletion requires confirmation and removes only the SQLite record; saved artifacts remain on disk. |
| Detection Analytics | Descriptive summaries for the active session batch, not a global persistent-history report. |
| Model Evaluation | Displays saved evaluation artifacts; it does not rerun evaluation. |
| Settings / Project Information | Project information and controls to clear a session batch and its staged files. |

`Image Inspection` and `Reconstruction Analysis` branches remain in `app.py`, but are not included in the current navigation tuple.

The application uses a shared deep-ocean design system in `ui/theme.py`, defaulting to midnight blue with charcoal-blue surfaces, restrained cyan/turquoise accents, high-contrast text, and a coordinated light theme. Reusable CSS styles the sidebar, page headers, controls, tables, cards, and visualization frames; chart and sonar colors derive from the same palette. The sidebar groups navigation and includes an accessible brand caption. A presentation-mode toggle remains available. The prior platform-readiness and model-evidence panels are not part of the current Dashboard.

## 3. Current Workflow and Data Flow

### Batch processing

1. The single uploader accepts supported image files, directories, and ZIP archives. Batch selection and confidence/MSE controls are separate from the uploader.
2. `src.batch_processing.stage_uploads` validates and stages inputs under generated names in a temporary workspace. It rejects unsafe ZIP paths, enforces configured limits, and deduplicates exact bytes using SHA-256.
3. Batch state and individual processing results live in Streamlit session state. Processing can be resumed in chunks of up to ten images.
4. YOLO and autoencoder inference run independently. Their outputs and errors are recorded separately.
5. Processed scan data and reviewer decisions are saved to SQLite. Available original/model artifacts are copied into `results/inspection_history/<sha256>/` so they outlive temporary batch staging.
6. Results and selected artifacts can be exported as CSV, JSON, or ZIP.

### Inspection and review

- The queue prioritizes scans using YOLO confidence/detection and reconstruction-threshold signals. Categories such as `Review First`, `Review`, `No Model Flag`, and `Processing Failed` are rules, not model classes.
- Reviewer status is one of `Unreviewed`, `Confirmed`, `Rejected`, or `Uncertain`; notes are stored separately from model output.
- History rows can reopen the saved record in the queue. Review updates there write back to the scan record.
- Removing a history entry does **not** delete its saved image or model-output files.

### 3D visualizations

`ui/sonar_visualization.py` builds linked Plotly views from the original image, actual YOLO detections, and the actual autoencoder error map:

- The sonar surface uses normalized image intensity as **simulated height**, not measured depth.
- The illustrative 3D detection scene uses a sonar-textured synthetic surface and simulated object geometry. Shipwreck and ghost-net meshes are illustrative; other detections use simulated bounding proxies. YOLO provides only 2D classes, boxes, and confidence, not 3D shape, height, range, or depth.
- XY placement follows source-image YOLO box coordinates. Object selection highlights the corresponding object in both 3D views.
- The autoencoder absolute-error heatmap is separate and aspect-preserving. It is not replaced with synthetic data if the model output is unavailable.

No seabed depth, bathymetry, or geospatial measurements are inferred.

## 4. Architecture and Key Modules

```text
Streamlit browser
       |
       v
     app.py
     /   \
    v     v
 YOLO   Autoencoder
   |         |
 class/box   reconstruction/MSE/error map
      \     /
  independent review rules
       |
       +--> session-state batches and temporary staging
       +--> local SQLite scan/reviewer records
       +--> saved inspection artifacts
```

| File/module | Responsibility |
|---|---|
| `app.py` | Navigation, UI, cached model loading, inference orchestration, batch lifecycle, scan persistence, reviewer actions, analytics, and downloads. |
| `src/config.py` | Shared paths, image/model settings, thresholds, supported formats, and batch/export limits. |
| `src/inference.py` | Upload decoding, autoencoder preprocessing, threshold validation, model loading, and reconstruction. |
| `src/batch_processing.py` | Upload/archive safety, staging, deduplication, processing chunks, review categories, and priority signals. |
| `src/database.py` | SQLite projects/scans, schema initialization and migration, review updates, search, statistics, and record deletion. |
| `src/models/autoencoder.py` | `SonarAutoencoder` PyTorch architecture. |
| `ui/sonar_visualization.py` | Plotly sonar-intensity surface, separate error heatmap, illustrative 3D detection scene, and linked selection. |
| `ui/theme.py`, `ui/components.py`, `ui/charts.py` | Shared palette/theme, Streamlit UI helpers, and chart construction. |
| `src/evaluate_models.py` | Saved-artifact generation for YOLO and autoencoder evaluation; evaluation is a separate CLI workflow. |
| `scripts/download_artifacts.py` | Dataset download and checksum-verified model download helper. |
| `scripts/train_yolo.py`, `src/train_autoencoder.py` | Explicit training workflows; neither is required for normal inference. |
| `scripts/dataset_qa/` | Dataset pairing, labels, dimensions, and annotation utilities. |

## 5. Persistence and Data Model

`src/database.py` uses SQLite with WAL mode and foreign keys. The default database path is the project-root `marinescanai.db`; `MARINESCANAI_DB` can override it.

The schema has:

- **`projects`**: project ID, name, description, and UTC creation/update times.
- **`scans`**: project ID, filename, SHA-256, size, UTC scan time, YOLO confidence, MSE threshold, detection count and JSON detections, MSE, model review category, human decision/notes, model hashes, and artifact paths.

Schema initialization adds newer artifact-path columns to an existing `scans` table. `detections` and `model_hashes` are JSON text. The application uses the `MarineScanAI Review Records` project for persistent scan history.

Batch metadata and unprocessed/session queue state are not persisted as complete batch objects. SQLite history is local to the app host. The database path can be changed independently of the artifact root, which remains under `results/inspection_history/`.

## 6. Models, Dataset, and Evaluation

Configured local artifacts:

- YOLO checkpoint: `models/yolov8_best.pt` (required; the app raises an error if it is missing rather than silently selecting a different checkpoint).
- Autoencoder checkpoint: `models/sonar_autoencoder_v2_20261208.pth`.
- Provisional MSE threshold: `results/autoencoder/anomaly_threshold_runtime_20261208.json`.
- Saved evaluation JSON: `results/evaluations/runtime_release_20261208_candidate/`.

YOLO inference uses 640-pixel input and NMS IoU 0.5. Autoencoder preprocessing converts RGB input to grayscale, resizes to 128 × 128, and computes MSE and absolute pixelwise error.

The saved test evaluation reports precision 0.712285, recall 0.662486, mAP@50 0.655956, and mAP@50–95 0.524320. The README documents a SHA-256 mismatch between the saved YOLO evaluation checkpoint and the currently configured checkpoint; therefore these saved YOLO metrics are historical and are **not verified performance for the current model**. The saved autoencoder validation mean MSE is 0.0062986637, with provisional threshold 0.0145705450; reconstruction error is a review signal, not an anomaly probability.

The DRISHTI dataset is present in this workspace but excluded by `.gitignore`; a fresh checkout may not include it. The dataset is needed for training/evaluation, not for normal app inference. Dataset provenance and license are documented in `drishti_dataset/README.md` and the Hugging Face dataset card.

## 7. Configuration and Limits

Key values in `src/config.py` and `.streamlit/config.toml`:

| Setting | Value |
|---|---:|
| Supported batch image formats | JPG/JPEG, PNG, BMP, TIF/TIFF |
| Maximum candidate images per batch | 1,000 |
| Maximum expanded batch content | 512 MiB |
| Maximum size per image | 25 MiB |
| Maximum total uploaded content | 200 MiB |
| Maximum pixels per image | 40 million |
| Processing chunk size | 10 images |
| ZIP export limit | 50 images / 100 MiB |
| Streamlit per-file upload limit | 25 MiB |
| Default YOLO confidence | 0.25 |
| YOLO image size / NMS IoU | 640 / 0.5 |
| Autoencoder image size | 128 × 128 |

`requirements.txt` pins matplotlib 3.11.2, NumPy 2.4.6, pandas 3.1.1, opencv-python 5.0.0.93, Pillow 12.3.0, Plotly 6.3.0, Streamlit 1.66.1, PyTorch 2.14.1, torchvision 0.29.1, Ultralytics 8.4.185, and huggingface_hub 2.1.1. The Dockerfile and CI workflow target Python 3.11.9; CUDA/CPU PyTorch wheel selection depends on the host.

## 8. Repository Layout

```text
MarineScanAI/
├── app.py
├── PROJECT_CONTEXT.md
├── README.md
├── requirements.txt
├── .streamlit/config.toml
├── docs/                         # methodology, limitations, reports, user guide, diagrams
├── models/                       # configured YOLO and autoencoder checkpoints in this workspace
├── results/
│   ├── autoencoder/               # threshold and reconstruction artifacts
│   ├── evaluations/runtime_release_20261208_candidate/ # current checkpoint-matched release evaluation
│   └── inspection_history/        # persistent scan artifact files (ignored)
├── scripts/
│   ├── dataset_qa/
│   ├── download_artifacts.py
│   └── train_yolo.py
├── src/
│   ├── calibrate_anomaly.py
│   ├── batch_processing.py
│   ├── config.py
│   ├── database.py
│   ├── evaluate_autoencoder.py
│   ├── evaluate_models.py
│   ├── evaluate_shipwrecks.py
│   ├── inference.py
│   ├── models/autoencoder.py
│   └── train_autoencoder.py
├── ui/                            # theme, components, charts, sonar visualization
└── tests/
    ├── test_batch_processing.py
    ├── test_config.py
    ├── test_dashboard.py
    ├── test_database.py
    ├── test_dataset_qa.py
    ├── test_download_artifacts.py
    ├── test_inference.py
    ├── test_sonar_visualization.py
    └── test_ui.py
```

The repository also contains Docker/CI configuration and project/evaluation reports. The local dataset, training runs, and most model binaries are excluded by `.gitignore`; the two configured checkpoints are explicitly allowlisted, but a deployment still needs both files at their configured paths.

## 9. Run and Test

From the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run the complete test suite:

```powershell
python -m unittest discover -s tests -v
```

The suite currently covers batch processing, configuration, a Streamlit `AppTest` workflow, SQLite persistence/migration, dataset QA, artifact downloads, inference, 3D visualization, and UI theming. Verified on 2026-12-01: **78 tests passed** with the project virtual environment.

Run evaluation into a new output directory:

```powershell
python src\evaluate_models.py --split test --output-dir results\evaluations\my_test_run
```

The evaluator does not train models and refuses to overwrite an existing output directory. `scripts/download_artifacts.py` can fetch the dataset and can download a model only when supplied an approved URL and expected SHA-256.

The repository includes a CPU-oriented Dockerfile and a GitHub Actions unittest workflow. README deployment guidance covers Streamlit Community Cloud, but the app has no authentication, shared multi-user persistence service, or external object store. Community Cloud local disk is ephemeral.

## 10. Current Limitations and Maintenance Notes

- No login, roles, shared review database, or durable multi-user audit trail is implemented.
- Batch staging is session-local and temporary; SQLite and artifacts are local files. Backups and persistent shared storage are not configured.
- The application requires its configured model and threshold artifacts at startup. The dataset is optional for inference but required for training/evaluation.
- The autoencoder has no ground-truth anomaly class or calibrated anomaly probability. Human review remains essential.
- The 3D twin is an illustration, not bathymetry. Surface height and object geometry are simulated.
- Saved YOLO metrics do not verify the currently configured checkpoint because of the recorded hash mismatch.
- The README feature list still mentions Dashboard platform-readiness indicators; the current Dashboard omits those panels.
- The project has no separate REST/GraphQL API. Browser interaction is through Streamlit widgets and session state.
