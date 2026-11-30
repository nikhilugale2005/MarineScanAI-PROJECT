# MarineScanAI User Guide

## Requirements

- Windows (PowerShell commands below), Python 3.11, and the project dependencies.
- Existing YOLO and autoencoder checkpoints at the paths described below.
- Dataset directories are required for full evaluation; single-image dashboard inference requires checkpoints and threshold JSON.
- CUDA is optional. CPU is selected when CUDA is unavailable.

## Installation

From the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For CUDA, install PyTorch and torchvision builds appropriate for the installed driver using the official PyTorch installation selector. Then install the other requirements into the same environment.

## Dataset setup and configuration

The configuration in `drishti.yaml` expects:

```text
drishti_dataset/
  train/images/  train/labels/
  val/images/    val/labels/
  test/images/   test/labels/
```

The dataset is not bundled. The dataset card points to `rehan9599/drishti-sss` on Hugging Face and declares CC-BY-SA-4.0. One optional download method is:

```powershell
python -m pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='rehan9599/drishti-sss', repo_type='dataset', local_dir='drishti_dataset')"
```

Check downloaded content and licensing in `drishti_dataset/README.md`. Preserve upstream attribution.

## Model checkpoints

The app requires the YOLO checkpoint at `runs/detect/runs/detect/shipwreck_experiment/weights/best.pt`; it does not silently fall back to another run. The autoencoder checkpoint is `models/sonar_autoencoder.pth`, and threshold JSON is `results/autoencoder/anomaly_threshold.json`. The YOLO artifact is ignored/not tracked in this checkout; obtain it from the project owner’s approved source and verify the SHA-256 value in `results/evaluations/final_20261105/yolo_evaluation.json`. Do not substitute an unverified checkpoint without noting that results may differ.

## Start the dashboard

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

Open the local address printed in the terminal.

## Image analysis and batch inspection

1. Open **Batch Analysis**. Upload one sonar image, select a folder containing JPG/JPEG/PNG/BMP/TIF/TIFF images, upload ZIP archives containing supported images, or combine these inputs. A single upload is processed as a one-image batch. Folder subdirectories are included. ZIP entries are flattened into generated staging names; unsafe paths and unsupported entries are skipped and reported.
2. Set the YOLO confidence and provisional MSE review thresholds and create a new batch. The threshold JSON value is the default. Upload fields clear after successful creation so the next batch starts with fresh inputs. Existing batches and their staged files remain available; use the batch selector in **Batch Analysis** or **Inspection Queue** to switch between them. Exact content duplicates within each batch are skipped by SHA-256.
3. Choose how many images to process in one run (10 by default), then select **Process selected images** or **Process all remaining images**. The all-remaining action continues through the whole queue automatically in internal chunks. Each image gets independent YOLO and autoencoder inference; one model's failure is recorded separately from the other. The workflow can be paused between runs, cancelled, and resumed.
4. Open **Inspection Queue** and choose the High priority, Mid priority, Low priority, or All images table. You can also filter by review category or human decision, search results, inspect the original, YOLO boxes and confidence scores, reconstruction, MSE, and error heatmap. Save a decision (`Confirmed`, `Rejected`, or `Uncertain`) with notes. YOLO and autoencoder outputs are independent; reconstruction error is a review signal, not a probability.
5. Open **Inspection History** to search all persisted scan records by filename, filter by reviewer decision or priority, and click an image to reopen its original image, YOLO detections, confidence scores, reconstruction error, and heatmap. History records and generated image artifacts are stored locally under `results/inspection_history/`.
6. Open **Detection Analytics** for counts and distributions from the active batch. The page labels these as descriptive batch statistics, not model evaluation metrics.
7. Export a CSV, JSON summary, or ZIP containing selected originals and available model outputs. Download exports before ending the session.

Batch limits are 1,000 candidate images, 512 MiB total expanded image data, 25 MiB and 40 million pixels per image, and 200 MiB total uploaded content. ZIP exports are limited to 50 selected images and 100 MiB. Scan measurements and saved review decisions persist in the local SQLite database under the **MarineScanAI Review Records** project. Batch inputs and intermediate files are staged temporarily; saved scan images and model outputs are retained under `results/inspection_history/` for the Inspection History page. The application does not save these results to the training dataset or model checkpoints.

Review categories are transparent workflow rules: `Review First` means detections exist and reconstruction MSE exceeds the provisional threshold; `Review` means a configured review trigger fired (including no detections or a low-confidence detection); `No Model Flag` means no configured trigger fired; `Processing Failed` means a model or output-processing step failed. None is a combined probability or safety conclusion.

Queue priority is a separate workflow ordering: YOLO confidence is Low below 0.50, Medium from 0.50 to below 0.75, and High from 0.75 upward. Reconstruction error is Normal below half the batch MSE threshold (T), Medium from 0.5T through T, and High above T. High reconstruction error and Pending/Failed records are High priority; only High YOLO confidence with Normal reconstruction error is Low priority; other analyzed combinations are Medium. This ordering is for human review, not a probability or diagnosis.

## Run evaluation

The complete evaluation is already saved under `results/evaluations/final_20261105/`. To reproduce in a new directory:

```powershell
python src\evaluate_models.py --split test --output-dir results\evaluations\reproduction_01
```

It evaluates all test images plus all validation images for reconstruction analysis. It refuses to reuse an existing output folder. Do not execute training scripts for routine inference or evaluation.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

## Troubleshooting

- **Checkpoint not found:** place the primary YOLO checkpoint at the exact path above; the app intentionally does not substitute the separate fallback run.
- **CUDA out of memory:** restart the app and use a CPU-only PyTorch environment; evaluation uses batch 4 and zero workers.
- **Invalid/corrupt upload:** re-export the source as JPG/PNG/BMP and try again.
- **Threshold JSON error:** check that it is valid JSON and includes a finite, non-negative `percentile_95_mse` (or supported `threshold` field).
- **Missing dataset:** single-image dashboard use does not need the full dataset, but split evaluation requires `drishti.yaml` paths and corresponding image/label folders.
- **Port already in use:** stop only the known MarineScanAI Streamlit process or launch with `--server.port 8503`.
