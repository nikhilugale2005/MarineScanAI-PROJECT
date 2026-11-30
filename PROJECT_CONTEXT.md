# MarineScanAI Project Context

This file describes the workspace as inspected on 2026-11-13. It is based on the source, configuration, tests, local artifacts, and project documentation present in this checkout. Reported historical measurements are identified as saved artifacts, not claims that this inspection reran model evaluation.

## 1. Project Summary

MarineScanAI is a Python/Streamlit demonstration for reviewing side-scan sonar imagery. It combines:

- A YOLO detector that returns object classes, confidence values, bounding boxes, and an annotated image.
- A convolutional autoencoder that reconstructs a grayscale 128×128 image and returns reconstruction MSE and a pixelwise absolute-error map.
- A human-review workflow that presents the two model outputs independently and applies transparent queue rules. It does not calculate a combined score or a debris/anomaly probability.

The configured detection classes are `crab_pot`, `submarine_pipeline`, `shipwreck`, `ghost_net`, and `mine_cylinder`. The local dataset documentation says crab-pot examples are omitted from this release and ghost-net examples are synthetic.

The available docs describe the project as ready for demonstration or academic submission with explicit caveats. The code provides a functional local dashboard, but no production deployment, authentication, durable review store, or service operations configuration is present. Calling it production-ready would not be supported by this workspace.

## 2. Tech Stack

| Area | Evidence in this workspace |
|---|---|
| Language | Python. The docs recommend Python 3.11. |
| UI/application | Streamlit; `app.py` is the dashboard and uses Streamlit session state, cached resources/data, widgets, and `streamlit.testing.v1.AppTest`. |
| Detection | Ultralytics YOLO, called through `ultralytics.YOLO`. The app uses a local checkpoint. |
| Reconstruction / tensors | PyTorch and torchvision. |
| Images / numerics / plots | Pillow, NumPy, Matplotlib, and OpenCV (listed in requirements; OpenCV is used by annotation utilities). |
| Storage | No application database or ORM is present. Batch records and reviewer data live in Streamlit session state; images and batch outputs are staged in a temporary local directory. Evaluation artifacts are written as JSON, CSV, PNG, and related files. |
| External services | No runtime HTTP/API integration is present in the application source. The dataset README and user guide refer to the Hugging Face dataset `rehan9599/drishti-sss` as an optional download source. |
| Tests | Python `unittest`; dashboard workflow is exercised with Streamlit `AppTest`. |
| Build/deployment | The repository includes a `Dockerfile` for a local containerized Streamlit app and a GitHub Actions workflow at `.github/workflows/tests.yml`; it does not define a production deployment manifest or hosted service. |

`requirements.txt` pins the project dependencies and versions: `matplotlib==3.11.2`, `numpy==2.4.6`, `opencv-python==5.0.0.93`, `Pillow==12.3.0`, `streamlit==1.66.1`, `torch==2.14.1`, `torchvision==0.29.1`, `ultralytics==8.4.185`, and `huggingface_hub==2.1.1`. The README additionally documents a recommended environment of Python 3.11.9 and a compatible CUDA CPU fallback matrix for PyTorch/torchvision.

## 3. Folder Structure

Generated caches, virtual-environment contents, and per-image run outputs are omitted from this tree.

```text
MarineScanAI/
├── app.py                              # Streamlit UI, inference orchestration, review queue, and exports
├── requirements.txt                    # Pinned Python dependency versions
├── drishti.yaml                        # Ultralytics dataset paths and class IDs/names
├── README.md                           # User-facing overview, setup, operation, and evaluation notes
├── PROJECT_CONTEXT.md                  # This code-grounded handoff document
├── MARINESCANAI_BATCH_IMPLEMENTATION_REPORT.md # Batch feature scope and its recorded verification
├── MARINESCANAI_COMPLETE_PROJECT_AUDIT.md      # Project status, evaluation, and audit record
├── MARINESCANAI_TECHNICAL_IMPROVEMENT_REPORT.md # Technical findings and recommendations
├── annotation_check.jpg                # Annotation visualization artifact
├── shipwreck_evaluation_results.csv    # Saved evaluation-related CSV artifact
├── yolov8n.pt                           # Local YOLO model artifact; not the app's configured checkpoint
├── data/                                # Present but contains no files in this checkout
├── docs/
│   ├── LIMITATIONS.md                   # Dataset, model, and readiness caveats
│   ├── METHODOLOGY.md                   # Preprocessing, training, and evaluation methodology
│   ├── MODEL_EVALUATION.md              # Saved evaluation metrics and interpretation
│   ├── PRESENTATION_CONTENT.md          # Presentation material
│   ├── PROJECT_ARCHITECTURE.md          # Text description and links to architecture diagrams
│   ├── PROJECT_REPORT.md                # Project/report narrative
│   ├── USER_GUIDE.md                    # Installation, operation, and troubleshooting
│   ├── project_architecture.png         # Architecture figure
│   └── diagrams/                        # YOLO, autoencoder, pipeline, system, and review figures
├── drishti_dataset/                     # Local YOLO-format dataset; ignored by Git
│   ├── README.md                        # Dataset provenance, license, contents, and caveats
│   ├── drishti.yaml                     # Dataset config copy
│   ├── train/{images,labels}/           # 3,875 local images and 3,875 labels
│   ├── val/{images,labels}/             # 630 local images and 630 labels
│   └── test/{images,labels}/            # 700 local images and 700 labels
├── models/
│   └── sonar_autoencoder.pth            # Autoencoder checkpoint
├── notebooks/                           # Present but contains no files in this checkout
├── results/
│   ├── evaluation_report.md             # Single-image evaluation note
│   ├── autoencoder/
│   │   ├── anomaly_threshold.json       # Provisional validation-MSE threshold
│   │   └── *.png                        # Reconstruction visualization artifact(s)
│   ├── evaluations/final_20261105/      # Saved YOLO and autoencoder metrics/plots/CSV
│   └── shipwreck_30epoch/               # Saved shipwreck example result
├── runs/                                # Local Ultralytics training/prediction/validation outputs
│   └── detect/runs/detect/shipwreck_experiment/weights/best.pt
│                                        # App's required primary YOLO checkpoint
├── src/
│   ├── inference.py                     # Shared image/model loading and reconstruction helpers
│   ├── batch_processing.py              # Upload staging, archive safety, deduplication, and queue rules
│   ├── models/autoencoder.py            # Autoencoder module
│   ├── evaluate_models.py               # Full-split YOLO and autoencoder evaluator
│   ├── evaluate_autoencoder.py          # Single-image reconstruction visualization script
│   ├── evaluate_shipwrecks.py           # Shipwreck-only prediction diagnostic
│   ├── train_autoencoder.py             # Autoencoder training script
│   ├── calibrate_anomaly.py             # Validation-MSE threshold calibration script
│   ├── check_empty_labels.py            # Counts empty/non-empty YOLO label files
│   ├── check_image_sizes.py             # Counts image dimensions by split
│   ├── check_pairs.py                   # Checks image/label counts, extensions, and missing pairs
│   ├── class_distribution.py            # Counts annotation classes by split
│   ├── dataset_check.py                 # Prints train data, class counts, and label-format checks
│   ├── validate_labels.py               # Checks YOLO label field counts/ranges
│   ├── compare_boxes.py                 # One-image prediction/ground-truth and IoU comparison
│   ├── draw_one_annotation.py           # Draws a hard-coded sample annotation
│   └── visualize_annotations.py         # Selects/prints the first training image path; no display workflow follows
└── tests/
    ├── test_inference.py                # Inference/model/threshold tests
    ├── test_batch_processing.py         # Upload staging and review-rule tests
    └── test_dashboard.py                # Streamlit AppTest end-to-end workflow
```

`src/data/`, `src/evaluation/`, and `src/utils/` exist but contain no source files in this checkout. `weights/` contains a local `yolo26n.pt` artifact; neither it nor the root `yolov8n.pt` is the path configured by the dashboard. The primary YOLO checkpoint and dataset are ignored by Git patterns; a fresh clone may therefore lack them.

## 4. Architecture

The Streamlit process is both the UI and application orchestrator; there is no separate backend service. The two model paths share the uploaded image but do not feed into one another:

```text
Browser / Streamlit widgets
          |
          v
        app.py
       /      \
      v        v
 Ultralytics   grayscale 128x128
 YOLO          PyTorch autoencoder
   |                |
 class/score/box     reconstruction/MSE/error map
       \             /
        independent review guidance
                  |
       Streamlit results / downloads
```

For batch use, `src.batch_processing.stage_uploads` validates upload names/extensions, enforces configured byte/image-count limits, expands ZIP members into generated staging filenames, and deduplicates exact bytes with SHA-256. `app.py` stores batch metadata and per-image results in `st.session_state`, stages files under a temporary directory, and processes up to ten images per button action. Review status/notes remain distinct from model results.

Main entry point: `python -m streamlit run app.py`. Streamlit executes `app.py` top-to-bottom; page selection and rendering are at module scope rather than behind a `main()` function. The separate evaluation CLI entry point is `src/evaluate_models.py:main`.

## 5. Key Modules and Files

| File/module | Responsibility and notable functions/classes | Main dependencies |
|---|---|---|
| `app.py` | Dashboard pages, model loading/caching, inference orchestration, batch session lifecycle, output writing, analytics, reviewer UI, and downloads. Important functions: `load_yolo`, `load_autoencoder_on`, `create_batch`, `process_batch_chunk`, `run_yolo_detection`, `run_autoencoder_analysis`, `run_analysis`, `batch_csv_bytes`, `batch_summary_json`, `selected_results_zip`. | Streamlit, PyTorch, Pillow, NumPy, Matplotlib, `src.inference`, `src.batch_processing`. |
| `src/inference.py` | Shared upload decoding, preprocessing, threshold validation, model loading, and autoencoder reconstruction. Functions: `load_uploaded_image`, `preprocess_image`, `load_threshold`, `exceeds_threshold`, `load_autoencoder_model`, `load_yolo_model`, `reconstruct`. | Pillow, torchvision, PyTorch, Ultralytics, `SonarAutoencoder`. |
| `src/batch_processing.py` | Safe archive member checks, chunked staging, limits, SHA-256 duplicate detection, and transparent review categories. Functions: `_safe_archive_member`, `stage_uploads`, `review_category`. | Python standard library (`hashlib`, `zipfile`, `pathlib`, `os`, `uuid`, `io`). |
| `src/models/autoencoder.py` | Defines `SonarAutoencoder(nn.Module)`, a four-stage convolutional encoder and transposed-convolution decoder. | PyTorch. |
| `src/evaluate_models.py` | Evaluates YOLO on the selected dataset split and the autoencoder on validation images; writes metric JSON/CSV/plots and offers an NMS comparison mode. Functions: `evaluate_yolo`, `evaluate_autoencoder`, `compare_nms_settings`, `main`. | Ultralytics, PyTorch, torchvision, NumPy, Matplotlib, `src.inference`. |
| `src/train_autoencoder.py` | Defines `SonarDataset` and trains the autoencoder for 10 epochs with Adam/MSE, saving the best state dict to `models/sonar_autoencoder.pth`. | PyTorch, torchvision, Pillow, `SonarAutoencoder`. |
| `src/calibrate_anomaly.py` | Scores validation images and writes the provisional 95th-percentile MSE threshold JSON. | PyTorch, torchvision, Pillow, NumPy, `SonarAutoencoder`. |
| `src/evaluate_autoencoder.py` | Runs a hard-coded one-image reconstruction comparison and saves a visualization. | PyTorch, torchvision, Pillow, Matplotlib, `SonarAutoencoder`. |
| `src/evaluate_shipwrecks.py`, `src/compare_boxes.py` | Focused shipwreck prediction and box/IoU diagnostics; these are experiment scripts, not app routes. | Ultralytics, Pillow, Matplotlib, local dataset/checkpoint paths. |
| `src/check_empty_labels.py`, `src/check_image_sizes.py`, `src/check_pairs.py`, `src/class_distribution.py`, `src/dataset_check.py`, `src/validate_labels.py` | Dataset QA scripts for empty labels, dimensions, image/label pairing, annotation counts/classes, and YOLO label values. Mostly standalone scripts using hard-coded `drishti_dataset` paths. | Python standard library; Pillow in image-size check. |
| `src/draw_one_annotation.py`, `src/visualize_annotations.py` | Small annotation inspection utilities. The former draws a fixed sample box; the latter currently selects and prints the first training image path. | Pillow; OpenCV is imported in `visualize_annotations.py`. |
| `tests/test_inference.py` | Unit checks image input, preprocessing, threshold validation, checkpoint loading, and reconstruction results. | `unittest`, project inference code, local model artifacts. |
| `tests/test_batch_processing.py` | Unit checks ZIP staging, unsafe paths, deduplication, limits, and review categories. | `unittest`, `src.batch_processing`. |
| `tests/test_dashboard.py` | One Streamlit `AppTest` workflow covering navigation, single-image inference/download controls, batch, queue review, analytics, and cleanup. | `unittest`, Streamlit AppTest, local data/checkpoints. |

## 6. Data Flow

### Single-image batch

1. **Batch Analysis** accepts one supported image, a folder, ZIP archives, or a combination. A single upload follows the same batch pipeline as a larger upload.
2. `stage_uploads` validates and stages the image; `process_batch_chunk` invokes YOLO and autoencoder inference independently.
3. The UI applies the provisional MSE and confidence rules, then makes results available in **Inspection Queue** for review and export.

### Batch

1. The UI accepts supported image uploads and ZIP archives. Upload totals are checked before staging.
2. `stage_uploads` applies configured limits, skips unsafe/unsupported archive members with messages, hashes contents, and writes accepted images under generated names in a temporary workspace.
3. `create_batch` makes session-state records with processing/review status, thresholds, and model checkpoint hashes.
4. `process_batch_chunk` processes at most ten pending images on a user action. YOLO and autoencoder errors are recorded separately; successful outputs are written to the workspace.
5. `review_category` applies rule-based categories: `Review First`, `Review`, `No Model Flag`, or `Processing Failed`.
6. A reviewer can save status/notes in session state. Batch-only counts and distributions can be exported as CSV/JSON; selected image outputs can be packaged as ZIP.

### Evaluation

`src/evaluate_models.py` loads the dataset config and checkpoints, uses Ultralytics validation for YOLO, evaluates the autoencoder against the validation image split, then writes machine-readable metrics and plots to a new output directory. It does not train models.

## 7. Data Models / Database Schema

There is **no database schema**. The operational batch model is a set of Python dictionaries in Streamlit session state.

- **Batch dictionary:** `batch_id`, UTC `created_at`, temporary `workspace`, `records`, staging `errors` and `duplicates`, byte totals, YOLO `confidence`, MSE `threshold`, `checkpoint_hashes`, and lifecycle `state`.
- **Per-image record:** source `filename`, staged `path`, byte size and SHA-256; `item_id`; `processing_status`; rule `category`; `review_status` and `review_notes`; `detection_count`, `detections`, `confidence_scores`, and `mse`; reason strings; separate `yolo_error`, `autoencoder_error`, and `output_error`; and optional paths for annotated, reconstructed, error-map, and heatmap files.
- **Detection object:** class ID/name, confidence, and `xyxy` coordinates.
- **Dataset label:** one YOLO text row per object: `class_id x_center y_center width height`, normalized per `drishti_dataset/README.md`.
- **Autoencoder model:** one grayscale 128×128 input/output; no learned named entity or anomaly class is produced.

The project has no SQL/NoSQL entities, migrations, user table, or durable review history. CSV/JSON exports are files generated on demand, not database persistence.

## 8. API / Routes / Interfaces

No HTTP routes, REST/GraphQL API, or separately deployed service are defined. The browser-facing interface is a Streamlit page radio in `app.py`.

| Streamlit page | Purpose | Input | Output/state |
|---|---|---|---|
| `Dashboard` | Model status and saved evaluation summary | None | Metrics and navigation |
| `Batch Analysis` | Stage and process independent batches | One supported image, a folder, and/or ZIP archives; confidence and MSE thresholds | Batch selection, per-batch progress, CSV/JSON/ZIP downloads |
| `Inspection Queue` | Inspect independent results and record a decision | Batch selection, review status, notes | Reviewer changes in session state |
| `Detection Analytics` | Descriptive statistics for current batch | Current session batch | Charts and export controls |
| `Model Evaluation` | Display saved evaluation artifacts | Saved JSON files | Aggregate/per-class metrics and plots |
| `Settings / Project Information` | Project facts/status; clear active batch | Clear action | Deletes active temporary batch files and session references |

Notable Python interfaces:

| Function/command | Input → output/purpose |
|---|---|
| `src.inference.load_uploaded_image(upload, filename)` | Binary upload and optional filename → decoded RGB Pillow image; rejects empty, unreadable, or unsupported named formats. |
| `src.inference.reconstruct(model, image, device)` | Autoencoder, RGB image, device → reconstruction tensor, scalar MSE, absolute-error tensor. |
| `src.batch_processing.stage_uploads(uploads, destination, limits...)` | `(name, bytes)` uploads → staged item metadata, warnings, duplicates, and byte totals. |
| `src.batch_processing.review_category(...)` | Detection count, MSE/threshold, confidence values, optional model errors → category and human-readable reasons. |
| `python src\evaluate_models.py --split test --output-dir <new-dir>` | CLI evaluation; writes a new output directory, refusing an existing directory. |
| `python -m streamlit run app.py` | Starts the interactive dashboard. |

## 9. Configuration

- `requirements.txt`: pinned dependency versions for the Python environment used by the project.
- `drishti.yaml`: dataset root (`drishti_dataset`), train/val/test image paths, and five class names/IDs. The local dataset also has a `drishti_dataset/drishti.yaml` copy.
- `app.py`: fixed paths for the primary YOLO checkpoint (`runs/detect/runs/detect/shipwreck_experiment/weights/best.pt`), autoencoder (`models/sonar_autoencoder.pth`), anomaly threshold JSON, and saved evaluation JSON files. The app does not silently select a fallback YOLO checkpoint.
- Device selection in `app.py` and scripts is CUDA if available, otherwise CPU.
- Batch constraints are constants: up to 1,000 image candidates; 512 MiB expanded content; 25 MiB per image; 200 MiB total uploaded bytes; 40 million pixels per batch image; chunks of 10; ZIP exports up to 50 selected images and 100 MiB.
- `.gitignore` excludes `.venv`, caches, `drishti_dataset/`, `runs/`, model formats such as `.pt`/`.pth`, and environment files. The local primary YOLO checkpoint and dataset are therefore not guaranteed to exist in a clean clone.
- No application environment variable names, `.env.example`, secrets manager, or deployment-specific environment configuration were found. No secret values are included here.
- Deployment/build configuration is limited to `Dockerfile` and `.github/workflows/tests.yml`; there is no production deployment manifest in this checkout.

## 10. How to Install, Run, Build, and Test

Commands documented in `README.md` and `docs/USER_GUIDE.md` (PowerShell, from the project root):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For CUDA, the docs instruct installing a compatible PyTorch/torchvision wheel using the official PyTorch selector before/alongside remaining requirements. The project README says the app selects CUDA when available and otherwise uses CPU.

The dataset download instructions in `docs/USER_GUIDE.md` are optional for inference when local files are already available:

```powershell
python -m pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='rehan9599/drishti-sss', repo_type='dataset', local_dir='drishti_dataset')"
```

Run the dashboard:

```powershell
python -m streamlit run app.py
```

Reproduce evaluation in a new directory (the output directory must not already exist):

```powershell
python src\evaluate_models.py --split test --output-dir results\evaluations\my_test_run
```

Run tests:

```powershell
python -m unittest discover -s tests -v
```

The repository includes a container build from the `Dockerfile` and a CI test workflow in `.github/workflows/tests.yml`. The container entrypoint runs the Streamlit app on port 8501:

```powershell
docker build -t marinescanai .
docker run --rm -p 8501:8501 marinescanai
```

For local development, the project root commands are:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

A runnable autoencoder training script exists at `src/train_autoencoder.py`; its invocation from the repository root is `python src\train_autoencoder.py`. Training is not required for dashboard inference or evaluation and overwrites the autoencoder checkpoint when it improves the script's selected loss. The README and user guide do not recommend running it as part of normal setup.

## 11. Testing

The test framework is `unittest`. Present files cover:

- Inference image validation, model/checkpoint loading, threshold JSON and comparison validation, tensor shape, MSE, and error-map output.
- Batch upload staging, ZIP path rejection, unsupported entries, exact-content deduplication, byte limits, empty supported-input handling, and review categories.
- A Streamlit `AppTest` workflow across single-image upload/inference/download controls, navigation, batch inference/exports, reviewer status/notes, analytics, and batch cleanup.

Verification performed for this context document: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` passed **14 tests**. Running the same command with the global Python interpreter failed to import Streamlit and PyTorch; use the project environment. The AppTest emitted a bare-mode `ScriptRunContext` warning, but passed.

Coverage does not include full stress tests at maximum batch limits, real browser file-save behavior, multi-user isolation, server restart/session-loss recovery, training reproducibility, or an end-to-end model-evaluation run as part of the unit suite. The batch implementation report also says ZIP staging is unit-tested but a ZIP archive was not driven through the full dashboard inference/download flow.

## 12. Problems Spotted

These are source observations, not results of a dedicated penetration test.

| File / lines | Observation |
|---|---|
| `app.py:1336-1350`; `src/inference.py:32-50` | The single-image path copies all uploaded bytes and fully decodes the image without an application-level byte or pixel ceiling. The batch path does enforce per-image byte and pixel ceilings (`app.py:382-390`). If the Streamlit app is exposed to untrusted uploads, this asymmetry can allow high memory/CPU use. |
| `app.py:863-930` | Startup tries to load YOLO, autoencoder, and threshold together; any one load failure is displayed and then `st.stop()` halts the app. This prevents using an otherwise available independent model path when another checkpoint/threshold is missing. |
| `src/train_autoencoder.py:17`; `src/evaluate_autoencoder.py:16` | These standalone scripts create output directories at module import time rather than only when their command execution starts. Importing them therefore has filesystem side effects. |
| `src/inference.py:19-25`; `src/train_autoencoder.py` preprocessing; `src/evaluate_models.py:35-42` | Grayscale/128×128 transforms are separately declared in inference, training, and evaluation. This duplication can drift unless updates are kept consistent. |
| `tests/` | There are no dedicated tests for the evaluator's reported metrics, calibration script, training loop, or CLI error paths. The current suite is useful for inference and dashboard behavior but does not establish those workflows' reproducibility. |
| `src/visualize_annotations.py` | The script currently chooses the first training JPG and prints its path; despite its name, the inspected file does not draw or display annotations. |
| `README.md`, `.gitignore`, `app.py` checkpoint constants | The app requires a specific local YOLO checkpoint path, while `runs/` and `*.pt` are ignored. The README documents external acquisition/checksum verification, but no automated artifact provisioning is present. Fresh-checkout runnability depends on obtaining the model artifact. |

No `TODO`, `FIXME`, `XXX`, or `NotImplemented` markers were found in the inspected Python source files. Project-wide security posture is **Unclear** beyond the observations above: no threat model, deployment boundary, or security test suite is provided.

## 13. Missing or Incomplete Features

- **Persistent review records:** reviewer decisions and notes exist only in the current Streamlit session. They are lost on session loss/process restart unless exported.
- **Multi-user workflow controls:** no application-level login, role/authorization system, shared database, or durable audit trail is present.
- **Ground-truth anomaly classification:** the autoencoder returns reconstruction error only. Saved evaluation artifacts state that anomaly labels are unavailable, so anomaly detection precision/recall/AUC is not implemented or measurable from these files.
- **Dataset/model provisioning:** the dataset and required primary YOLO checkpoint are local artifacts, not reliably available from a clean Git clone. README documents dataset acquisition, but no model-download mechanism is implemented.
- **Operational deployment:** no deployment manifest, health endpoint, container, or CI pipeline was found. Whether the app is intended for local-only use or a hosted deployment is Unclear.
- **Empty project directories:** `src/data/`, `src/evaluation/`, `src/utils/`, `data/`, and `notebooks/` contain no files in this checkout; their intended future roles are Unclear.
- **Single-image format difference:** single-image inspection accepts JPG/JPEG/PNG/BMP, while batch also accepts TIFF. Whether this difference is intentional is Unclear.

These are absences in the inspected workspace; they are not claims about plans outside the repository.

## 14. Key Code Snippets

### Autoencoder preprocessing — `src/inference.py`

```python
AUTOENCODER_TRANSFORM = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ]
)
```

### Independent YOLO prediction settings — `app.py` (`run_yolo_detection`)

```python
predict_options = {
    "source": image,
    "conf": confidence,
    "imgsz": 640,
    "iou": 0.5,
    "verbose": False,
}
```

### Reconstruction result — `src/inference.py` (`reconstruct`)

```python
with torch.no_grad():
    reconstruction = model(tensor)
    if reconstruction.shape != tensor.shape:
        raise ValueError(
            f"Autoencoder output shape {tuple(reconstruction.shape)} does not match input shape {tuple(tensor.shape)}."
        )
    mse = float(F.mse_loss(reconstruction, tensor).item())
error_map = (tensor - reconstruction).abs()
return reconstruction, mse, error_map
```

### Encoder/decoder structure — `src/models/autoencoder.py` (`SonarAutoencoder`)

```python
self.encoder = nn.Sequential(
    nn.Conv2d(1, 16, 3, stride=2, padding=1),
    nn.ReLU(inplace=True),
    nn.Conv2d(16, 32, 3, stride=2, padding=1),
    nn.ReLU(inplace=True),
    nn.Conv2d(32, 64, 3, stride=2, padding=1),
    nn.ReLU(inplace=True),
    nn.Conv2d(64, 128, 3, stride=2, padding=1),
    nn.ReLU(inplace=True),
)
self.decoder = nn.Sequential(
    nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
    nn.ReLU(inplace=True),
    nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
    nn.ReLU(inplace=True),
    nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
    nn.ReLU(inplace=True),
    nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
    nn.Sigmoid(),
)
```

### Archive path rejection — `src/batch_processing.py` (`_safe_archive_member`)

```python
normalized = name.replace("\\", "/")
member = PurePosixPath(normalized)
return (
    not member.is_absolute()
    and ".." not in member.parts
    and not normalized.startswith("/")
    and not (member.parts and ":" in member.parts[0])
)
```

### Rule-based review category — `src/batch_processing.py` (`review_category`)

```python
if detection_count > 0 and exceeds:
    return "Review First", reasons
if reasons:
    return "Review", reasons
return "No Model Flag", [
    "No configured review trigger was raised; this is not a safety conclusion."
]
```

### Streamlit page dispatch — `app.py`

```python
if selected_page == "Dashboard":
    page_heading(
        "Marine Intelligence Dashboard",
        "AI-powered underwater object detection and anomaly monitoring.",
    )
elif selected_page == "Batch Analysis":
    page_heading(
        "Batch Analysis",
        "Create independent sonar batches, run model analyses, and switch between their queues.",
    )
```

The UI dispatch is top-level Streamlit script logic, not a server-side route table.

## 15. Open Questions

- Is the intended target exclusively a local demonstration, or should the application be hosted for multiple users?
- If hosted, what authentication, authorization, privacy, retention, and audit requirements apply to sonar images and reviewer notes?
- What is the approved source and redistribution policy for the required YOLO checkpoint, which is not tracked by Git?
- Should multi-batch session state persist beyond the current Streamlit session?
- What is the intended minimum Python version and supported dependency/CUDA matrix? The docs recommend Python 3.11, but the dependency file does not pin versions.
- What license, if any, should apply to the project code? The dataset documents CC-BY-SA-4.0, but the inspected root does not include a software license.
- Are validation/test split overlap and the documented test-set NMS comparison acceptable for the intended claims? The project docs identify these as evaluation caveats, but the owner’s policy is not recorded here.
- Are the empty `data/`, `notebooks/`, and `src` subdirectories reserved for planned work or obsolete scaffolding?
