# MarineScanAI Technical Verification and Improvement Report

**Audit date:** 2026-11-08  
**Scope:** Existing software, model artifacts, dataset, evaluation, reproducibility, frontend, and performance. Presentation materials were not audited or modified.

## Executive summary

The current checkout contains working YOLOv8 and convolutional-autoencoder inference paths, saved evaluation artifacts, a Streamlit dashboard, and a local copy of the dataset. The recorded YOLO test metrics agree with the evaluation JSON, and the checkpoint SHA-256 recorded there matches the current primary YOLO checkpoint. The autoencoder evaluation statistics and provisional threshold are also present and internally consistent to practical precision.

The audit found several important qualifications and issues:

1. **The evaluation test split has been used for an NMS comparison.** The 23-image shipwreck diagnostic compares IoU 0.70 and 0.50 on test images, while the app uses 0.50. The test split is therefore not a fully untouched final holdout for development decisions.
2. **Dataset split independence is not established.** There is one exact-byte background image group represented in train, validation, and test. Filename stems also overlap across splits (124 train/val, 121 train/test, 120 val/test). The matching stems do not have identical decoded pixels, but their shared identifiers merit source/near-duplicate review. The dataset card also says a site-disjoint audit is pending.
3. **Historical training provenance is incomplete.** Four YOLO run configurations exist, but only two have epoch-level `results.csv` histories. The autoencoder training script is available, but no epoch-loss history or checkpoint-selection record was found.
4. **A user-facing stale-result bug exists.** Uploading a new valid image does not clear the previous analysis from Streamlit session state until the new analysis completes; old boxes, MSE, and download content can remain visible beside the newly uploaded original.
5. **One evaluation note is stale, and one prior audit statement overstates evidence.** The single-image `results/evaluation_report.md` says there was no full-dataset YOLO evaluation, despite the later 700-image evaluation. The previous complete-audit file calls the validation mean the autoencoder’s “best validation MSE,” which cannot be verified from the available training logs.
6. **Current automated checks pass, but browser-server availability was not confirmed.** The existing unit/AppTest suite passed (10 tests), and `pip check` found no broken requirements. The two shared browser pages reported unreachable Streamlit health endpoints during inspection. No new persistent server was started.

No model was retrained, no checkpoint or dataset file was modified, no Git commit or push was made, and no existing functionality was intentionally removed.

## Evidence labels

- **Verified:** Directly observed in the current source, dataset files, saved result artifacts, or a command/test executed during this audit.
- **Unverified:** The available artifacts do not establish the fact. A setting in a script is not proof that a historic run used that script unchanged.
- **Identified problem:** A reproducibility, methodology, software, or presentation issue supported by the observed evidence.
- **Recommendation:** Future work only; no implementation is made in this report.

## 1. YOLO training investigation

### Architecture, initialization, and run records

All four saved `args.yaml` records specify `model: yolov8n.pt`, `pretrained: true`, and the same five-class dataset config name `drishti.yaml`. This supports identifying the recorded model family as **YOLOv8n**. The project also contains a `yolo26n.pt` file, but the inspected training configs and application checkpoint candidates do not use it.

| Run record | Configured epochs | `results.csv` history | Batch | Image size | Workers | Device setting |
|---|---:|---|---:|---:|---:|---|
| `runs/detect/train/` | 2 | Not found | 8 | 640 | 8 | Automatic |
| `runs/detect/train-2/` | 2 | Not found | 4 | 640 | 4 | Automatic |
| `runs/detect/train-3/` | 2 | 2 rows | 4 | 640 | 0 | Automatic |
| `runs/detect/runs/detect/shipwreck_experiment/` | 30 | 30 rows | 4 | 640 | 0 | `0` |

Thus, **four training run records/configurations** are present, but completion cannot be confirmed for the first two because they have no epoch histories or retained run checkpoints. The 30-epoch shipwreck experiment and the 2-epoch `train-3` run have recorded histories. The primary checkpoint used by the final evaluation is the 30-epoch experiment’s `best.pt`.

The primary checkpoint SHA-256 in `results/evaluations/final_20261105/yolo_evaluation.json` is:

`3d02be382d82f6e29cbf456d2bca6a9bd1a06d06d26aec8425266fd8cca8e6d8`

The current file hash matches that value. The fallback checkpoint at `runs/detect/train-3/weights/best.pt` has a different hash and represents the separate 2-epoch run.

### Hyperparameters and augmentations

For the primary 30-epoch run, the saved config records:

- `imgsz=640`, `batch=4`, `workers=0`, `fraction=1.0`
- `optimizer=auto`, `lr0=0.01`, `lrf=0.01`
- `pretrained=true`, `resume=false`, `device=0`
- HSV augmentation: `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`
- Geometric augmentation: translate `0.1`, scale `0.5`, horizontal flip `0.5`; degrees, shear, perspective, and vertical flip are `0`
- Mosaic `1.0`; mixup, cutmix, and copy-paste `0`
- `close_mosaic=10`, deterministic mode enabled, seed `0`

`optimizer: auto` identifies the requested selection mode, **not the optimizer actually resolved by Ultralytics for that historic run**. The saved args do not include a resolved-optimizer record. Likewise, `lr0` is the configured initial learning rate; the exact learning-rate schedule and resolved optimizer should be taken from a run log if one exists.

The current environment is Python 3.11.9, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, and Ultralytics 8.4.185. The evaluation documentation reports an RTX 3060 Laptop GPU. These facts do not prove the exact Ultralytics build or GPU model used during each historic training run; the primary run config only says device `0`.

### Which images were used?

**Verified configuration:** The run configs point to `drishti.yaml`, use `fraction: 1.0`, and enable validation with `split: val`. The current local dataset contains 3,875 train images and 630 validation images. The autoencoder training source also scans all supported raster files recursively in `train/images`, without consulting labels.

**Not verified:** The saved YOLO args reference an old absolute `save_dir` under `<legacy training directory>`. There is no per-run manifest of image paths or dataset checksum. The current 3,875-image directory cannot therefore be proven byte-for-byte identical to the data consumed by the historic checkpoint. `fraction: 1.0` means the configured full split fraction, not proof that every expected file was successfully consumed.

The configs point validation to `val`; the inspected YOLO and autoencoder training source uses validation for metrics/checkpoint selection and does not use it for gradient updates. The inspected training code/configs do not point to `test`. **No evidence was found that test images were used for training**, though the lack of historical image manifests prevents an absolute assertion about all past activity.

**Test-set tuning qualification:** The saved NMS diagnostic explicitly compares IoU `0.7` and `0.5` on 23 labeled shipwreck images from `test`, and the current application uses IoU `0.5`. The artifact does not document the human decision process, so the exact causal selection is unverified; nevertheless, test data was used to compare a deployment setting. The reported test metrics should not be described as coming from a wholly untouched development process.

The local dataset card says 1,200 crab-pot tiles from an access-gated dataset were used as hard negatives for the shipped model but are omitted from this release. The current local train split has no crab-pot annotations. The historic run config names only `drishti.yaml`; it has no manifest establishing whether the omitted crab-pot images were present in that run’s data path.

## 2. Autoencoder training investigation

### Architecture and preprocessing

`src/models/autoencoder.py` defines:

- Input: one-channel `128×128` image.
- Encoder: four stride-2 convolutions, channels `1→16→32→64→128`, each followed by ReLU.
- Bottleneck tensor: `128×8×8`.
- Decoder: four stride-2 transposed convolutions, channels `128→64→32→16→1`, intermediate ReLUs, final Sigmoid.
- Output: same spatial shape as the input, bounded in `[0,1]`.

`src/train_autoencoder.py` configures grayscale conversion, resize to `128×128`, and `ToTensor()` scaling to `[0,1]`. It configures batch size 16, 10 epochs, Adam, learning rate `0.001`, and pixelwise MSE loss. The data loader shuffles the training set and uses zero workers.

### Training data and checkpoint selection

The training source would consume every supported image found recursively under `drishti_dataset/train/images`; it does not filter on YOLO labels or anomaly status. The local split contains both object-annotated and empty-label background images, so this is not a demonstrated normal-only training set. The contents’ actual anomalous/normal status is unavailable without anomaly labels.

The source also loads `val/images`, computes validation MSE under `no_grad`, and saves `models/sonar_autoencoder.pth` when the validation loss improves. **This describes the checked-in script, not a fully recorded historic training run.** No autoencoder epoch log, per-epoch loss CSV, TensorBoard record, epoch identifier, or checkpoint metadata was found. Consequently:

- The exact historic number of images consumed is not independently proven, although the current script/config would include all 3,875 local train images if run against this checkout.
- The exact historic epoch count and the best epoch are not verified; `EPOCHS=10` is the checked-in script setting.
- The actual training/validation loss history and the historical minimum validation loss are unavailable.
- The current evaluation mean MSE must not be relabeled as the best training validation loss without that history.
- The checkpoint is a state dictionary and does not itself document the training data manifest or selection epoch.

The training script writes to the fixed checkpoint path and will overwrite it if training is run again. It was not run during this audit.

### Provisional threshold

`src/calibrate_anomaly.py` reads validation images, computes per-image reconstruction MSE, and sets the threshold with `numpy.percentile(scores, 95)`. It writes `results/autoencoder/anomaly_threshold.json` with the evaluated-image count, mean, median, p95, p99, and a `provisional_95th_percentile` label.

The existing JSON reports:

- Validation images evaluated: 630
- p95 threshold: `0.01457054503262043`
- Mean MSE: `0.0062986636596352105`
- Median MSE: `0.005385626340284944`

The evaluation artifact independently reports the same threshold and 32/630 images above it. The threshold is **algorithmically defined by the empirical validation percentile, not shown to be manually chosen**, and the calibration script uses validation rather than test images. Its value is not a statistically validated anomaly boundary: there are no anomaly labels, no verified normal-only calibration population, no independent calibration split, and no reported confidence interval or sensitivity analysis. The training source also uses validation for checkpoint selection; if that was the historic procedure, calibrating on the same split reuses validation for two purposes.

The calibration script writes to a fixed JSON path without refusing to overwrite the existing threshold. It was not run during this audit.

## 3. Dataset audit

The dataset is physically present in the local working copy at `drishti_dataset/`, but it is ignored and not tracked in the Git checkout. This reconciles the main README’s “not included in this repository” statement with the local files.

### Split counts and class distribution

The audit scanned image files and YOLO labels in the three local splits. Counts below are **object annotations**, not image counts.

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| crab_pot | 0 | 0 | 0 | 0 |
| submarine_pipeline | 1,000 | 147 | 174 | 1,321 |
| shipwreck | 1,554 | 544 | 525 | 2,623 |
| ghost_net | 900 | 120 | 120 | 1,140 |
| mine_cylinder | 843 | 93 | 82 | 1,018 |
| **All annotations** | **4,297** | **904** | **901** | **6,102** |

The `drishti.yaml` class IDs match the configured order. Crab pot has no annotations in any local split. The dataset README says ghost-net imagery is synthetic and the crab-pot data used for the shipped model is omitted from this release.

### File and label integrity

| Split | Images | Label files | Empty labels | Missing image/label pairs | Unreadable images | Invalid annotation rows |
|---|---:|---:|---:|---:|---:|---:|
| Train | 3,875 | 3,875 | 500 | 0 | 0 | 0 |
| Validation | 630 | 630 | 70 | 0 | 0 | 0 |
| Test | 700 | 700 | 70 | 0 | 0 | 0 |

The label scan checked five-field YOLO rows, class IDs 0–4, normalized centers, and positive normalized width/height. Empty labels are valid negative/background samples, not missing label files. The audit’s image scan found no unreadable image in the supported image extensions.

Image dimensions are heterogeneous: 281 unique dimensions in train, 96 in validation, and 27 in test. The most common sizes are `640×640` and `640×500`; many other sizes remain. The autoencoder unconditionally resizes to a square, which changes aspect ratio for non-square inputs. YOLO uses Ultralytics preprocessing, which handles varying input dimensions differently.

### Duplicates and split overlap

- Exact SHA-256 scanning found **one image-content hash group shared across train, validation, and test**. The group consists of six differently named, empty-label `bg_...jpg` records: three in train, two in validation, and one in test. This is a confirmed exact duplicate background tile across all three splits.
- Exact duplicate groups within a split were also found: two in train and one in validation; test had none. The shared cross-split group accounts for a duplicate group within train and validation.
- Filename-stem overlap counts are 124 train/validation, 121 train/test, and 120 validation/test. Across the matching stems, no pair had identical decoded pixels in the audit; shared IDs alone do not prove identical image content. However, the repeated `synth_ghost_net_...` IDs and repeated source identifiers can indicate generator/source-family overlap and need provenance or perceptual-duplicate analysis.
- A site-disjoint split cannot be established from the available labels/metadata. The dataset card explicitly says the shipwreck site-disjoint audit is pending and notes overlapping retiles in test.

The exact background duplicate is a split-integrity defect even though its labels are empty; it may affect negative-image evaluation and reconstruction-error distribution. The broader stem overlaps and unverified site provenance mean independence cannot be assumed.

## 4. Data-leakage investigation

### Verified evidence

1. A byte-identical background image is present in all three splits under different filenames.
2. There are repeated filename stems across every split pair.
3. The dataset README documents potentially correlated/overlapping retiles and says site-disjointness is not established.
4. NMS IoU selection was compared using 23 labeled images from the test split.
5. The YOLO metric evaluation then evaluates the test split using NMS IoU 0.7; the application runs at IoU 0.5.

### Interpretation

The evidence supports **split contamination and development-set reuse risks**, but does not quantify their effect on the reported aggregate metrics. No claim is made that every repeated stem is an identical image or that all shipwreck sites overlap. The test split should be considered **partially exposed to model/deployment development**, not a pristine final holdout.

### Recommended resolution

Create a new, provenance-aware grouping and split using source survey/site/sequence IDs before deriving tiles. Deduplicate exact and perceptually near-identical images before assigning splits. Preserve the current original dataset and evaluation outputs; perform this as a separate derived dataset and new results directory. A newly site-disjoint test set is required for a defensible final generalization estimate.

## 5. YOLO evaluation verification

`results/evaluations/final_20261105/yolo_evaluation.json` records the full configured test split, primary checkpoint path and hash, validation configuration, aggregate metrics, per-class metrics, and confusion matrix. The checkpoint hash matches the current primary `best.pt`.

| Metric | Saved value | Rounded display |
|---|---:|---:|
| Precision | 0.7122851197425327 | 0.712285 |
| Recall | 0.6624864832392166 | 0.662486 |
| mAP@50 | 0.655956250868372 | 0.655956 |
| mAP@50–95 | 0.5243198813921472 | 0.524320 |

Per-class values:

| Class | Test instances | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|---:|
| crab_pot | 0 | N/A | N/A | N/A | N/A |
| submarine_pipeline | 174 | 0.98415312 | 0.98850575 | 0.99072832 | 0.80229552 |
| shipwreck | 525 | 0.46362219 | 0.38095238 | 0.37986014 | 0.20618959 |
| ghost_net | 120 | 0.99316129 | 1.00000000 | 0.99500000 | 0.97216794 |
| mine_cylinder | 82 | 0.40820388 | 0.28048780 | 0.25823655 | 0.11662648 |

Shipwreck and mine-cylinder are the weakest measured classes. Ghost-net results are synthetic-on-synthetic per the dataset card and should not be read as field performance. Crab-pot performance is not measured on this local test split.

The saved confusion matrix has rows = predicted class and columns = true class, with background row/column. It records 23,310 background-to-shipwreck false-positive entries, 3,973 background-to-mine-cylinder entries, and 95 missed shipwreck instances. These counts were generated at validator confidence `0.001`; they are not false-positive counts at the dashboard default confidence `0.25`. The validation run used image size 640, batch 4, workers 0, confidence 0.001, NMS IoU 0.7, and confusion-matrix matching IoU 0.45.

The artifact directory contains per-class metrics, a confusion matrix, and autoencoder plots. No PR, recall, or F1 curve image was found in the saved final-evaluation directory, despite `plots=true` in the evaluator configuration. Confidence scores are displayed as model scores; no score-calibration analysis was found, so they should not be described as calibrated probabilities.

### NMS diagnostic

The 23-image shipwreck diagnostic records:

- IoU 0.7: 35 detections, 18 ground-truth matches, 1 duplicate hit on a matched ground-truth object.
- IoU 0.5: 32 detections, 18 ground-truth matches, 0 duplicate hits on a matched ground-truth object.

This is a narrow subset comparison, not a full test-set NMS sweep. Since the app uses 0.5 while the full-split evaluation used 0.7, the published full-split metrics do not measure the app’s current NMS configuration.

## 6. Autoencoder evaluation verification

The saved full-validation artifact reports 630 images evaluated, no anomaly ground-truth labels, and these statistics:

| Statistic | MSE |
|---|---:|
| Mean | 0.006298663679947259 |
| Median | 0.005385626340284944 |
| Standard deviation | 0.004364572268868009 |
| Minimum | 0.000008783228622633033 |
| Provisional p95 threshold | 0.01457054503262043 |
| p99 | 0.018229662477970136 |
| Maximum | 0.02542632445693016 |
| Above threshold | 32 / 630 |

Recorded high-error samples are `synth_ghost_net_00017.png` (0.02542632445693016), `wreckR_ship-028_png.rf.cf785926dbec52131cd1e95de48f0fee.jpg` (0.021552205085754395), and `wreckR_plane-039_png.rf.8545fb972e5d318d5b8b4b117de06c81.jpg` (0.019828587770462036). The error-ranked low examples are background images. They are illustrative samples, not anomaly ground-truth classifications.

The JSON evaluation mean and threshold JSON mean differ by approximately `2.0e-11`; the threshold p95 is identical. A one-image audit-time inference produced MSE `0.005885042250156403`, versus `0.005885398481041193` in the historical sample report. Both are below the same threshold, but the small numerical discrepancy has not been traced to a specific cause. The sample report should remain the authoritative historical value; record the new spot-check separately rather than silently replacing it.

No false-positive/false-negative anomaly review rate can be measured without labeled anomalies. The current threshold can only be evaluated as an empirical validation-distribution cutoff.

## 7. Scientific correctness assessment

### Claims supported by the implementation

- YOLO returns object classes, boxes, and a confidence score; inference code does not combine it with reconstruction MSE.
- The autoencoder computes pixelwise reconstruction error and an image-level MSE.
- The threshold is named and described as provisional in the dashboard and technical docs.
- Human-review triggers are separate: no boxes, low-confidence boxes, and MSE above the cutoff.
- The full test YOLO and validation autoencoder metrics are present as separate evaluation records.

### Claims needing qualification or correction

1. **Stale scope statement:** `results/evaluation_report.md` is a one-image smoke report, but its limitation says the current YOLO validation was not full-dataset. A 700-image test-split evaluation is documented later. Reword it as “this report covers the single-image benchmark; see `docs/MODEL_EVALUATION.md` for the later full test-split evaluation.”
2. **Unsupported “best validation MSE” wording:** `MARINESCANAI_COMPLETE_PROJECT_AUDIT.md` calls approximately `0.006299` the best validation MSE. The artifact proves it is the mean MSE of the evaluated checkpoint on validation, not the historical minimum epoch loss. Replace with that exact meaning unless training logs establish the best epoch.
3. **Training-script settings are not historic proof:** The autoencoder script configures 10 epochs and the primary YOLO args configure 30, but no autoencoder history and only two of four YOLO `results.csv` records were found. Documentation should say “recorded script/config setting” where execution evidence is absent.
4. **Test independence is overstated if called untouched:** NMS was compared on test samples and the app uses the candidate IoU value. Disclose this use and reserve a new independent test set.
5. **Confidence wording:** YOLO confidence is not shown to be statistically calibrated. Prefer “model confidence score” and avoid calling it a probability.
6. **Anomaly naming:** The interface may retain “Anomaly Analysis” as a workspace title, but accompanying copy should continue to say “reconstruction-error review signal,” never “anomaly probability” or confirmed debris classification.

The main technical documentation generally treats MSE as a review signal and explicitly notes the lack of anomaly labels; that framing is appropriate.

## 8. Backend architecture and reliability

### Current implementation

- `app.py` caches the YOLO and autoencoder resources with `st.cache_resource`.
- `src/inference.py` validates uploads, loads checkpoints, loads the threshold, preprocesses grayscale autoencoder inputs, reconstructs, computes MSE, and forms the absolute error map.
- YOLO inference uses 640 input size and app NMS IoU 0.5; the autoencoder uses grayscale 128×128 input.
- The two paths are independent. Model-load and analysis exceptions are shown to the user rather than silently treated as success.
- `src/evaluate_models.py` creates a new output directory and refuses to overwrite an existing one.

### Identified implementation/tooling issues

1. **Stale analysis on a new valid upload:** `app.py` updates `sonar_image_bytes` and `sonar_image_name` but clears `sonar_analysis` only for an invalid upload. Until the user runs analysis on the new image, the prior analysis and its download buttons can still be displayed. Clear or explicitly mark old results as stale as soon as the uploaded bytes change.
2. **Different fallback checkpoint can load silently:** Both app and evaluator select the first existing checkpoint. If the preferred 30-epoch checkpoint disappears, the 2-epoch `train-3` checkpoint is silently substituted. That changes the model while the displayed evaluation metrics still describe the primary checkpoint.
3. **Training/calibration output clobber risk:** The autoencoder training script saves to the fixed `models/sonar_autoencoder.pth`; the calibration script writes to the fixed threshold JSON. Running either can overwrite the existing artifact. Use explicit versioned output paths and refuse overwrite by default.
4. **Autoencoder sample evaluator clobber risk:** `src/evaluate_autoencoder.py` writes the comparison to a fixed output filename and creates its output directory at import time. A rerun may replace that image.
5. **Session memory:** The app stores uploaded bytes and numpy result arrays in per-session state. No explicit upload-size cap, session-state cleanup policy, or decoded-pixel budget was found. Multiple sessions and large images can therefore grow process memory.
6. **Threshold control consistency:** The threshold override exists on Anomaly Analysis, while the Object Detection page’s review metric uses the loaded default threshold. A changed override is not shared with that page.
7. **Reproducibility metadata:** The YOLO evaluation stores a checkpoint hash; the autoencoder evaluation JSON does not store an autoencoder checkpoint hash or dataset manifest/hash.

No broad rewrite is recommended. The inference helpers are already centralized and the app has model caching.

## 9. Frontend review

### Strengths

- The inspected CSS uses the requested marine palette: `#0A3B25`, `#2A6151`, `#B2B7AA`, `#FCF7F0`, and `#D8C2A4`.
- Sidebar navigation, status indicators, model metrics, upload controls, detection results, reconstruction views, heatmap colour scale, review reasons, evaluation page, and downloads are present in code.
- The color scale is rendered alongside the reconstruction-error heatmap.
- Review text clearly explains that MSE is not a probability.
- Model information uses relative checkpoint paths in the interface.

### Usability and verification gaps

- A new valid upload can leave previous-image results visible (see backend issue above); this is the highest-priority UI correctness issue because it can misassociate results and exports with the selected image.
- The review threshold shown in Object Detection is the default even if the user overrides it in Anomaly Analysis.
- The displayed confidence percentage is not explicitly identified as uncalibrated.
- The responsive CSS has a small-screen media rule, but the three-column anomaly view, four-metric rows, tables, and sidebar have not been verified through current live browser interaction at tablet/mobile widths.
- The custom CSS relies on Streamlit DOM test IDs and `:has(...)`; frontend behavior may vary across browser/Streamlit releases.
- `src/evaluate_models.py` uses non-palette colors for its saved per-class plot (`#45d6c5`, `#f4c46a`), unlike the dashboard chart. This affects consistency of evaluation artifacts, not model inference.
- The shared browser pages at `localhost:8502` and `127.0.0.1:8503` reported that their Streamlit health endpoints were unreachable. The AppTest succeeded, but no live responsive/browser download test was performed during this audit.

## 10. Performance and dependency assessment

A focused, single-image profile was run on the known shipwreck sample with the existing checkpoints, Python 3.11.9, CUDA, and an NVIDIA GeForce RTX 3060 Laptop GPU:

| Operation | Measured result |
|---|---:|
| YOLO model load | 0.3788 s |
| YOLO first measured inference | 1.1056 s |
| YOLO warm inference median (3 runs) | 0.0277 s |
| Autoencoder model load | 0.0228 s |
| Autoencoder first measured inference | 0.0810 s |
| Autoencoder warm inference median (5 runs) | 0.0039 s |

This is a single-image microbenchmark, not a production latency claim. A separate fresh YOLO process had a 7.5095-second first call while initializing the CUDA path; a later explicit-GPU call in that same process took 0.202 seconds. Cold timings vary with process/CUDA initialization. The Ultralytics predictor/backend reported `cuda:0` in the device check. No robust process-wide VRAM, CPU utilization, concurrency, or long-session memory profile was performed; allocator counters alone do not represent total GPU memory.

The tested environment’s `pip check` passed with no broken requirements. `requirements.txt` is unpinned and there is no lock file, so a fresh install is not guaranteed to reproduce the current compatible set. PyTorch/CUDA wheel selection is explicitly environment-dependent. `opencv-python` is directly used by `src/visualize_annotations.py`, so it is not an unused dependency based on the source audit.

## 11. Technical limitations

- No normal/anomaly ground-truth labels exist for autoencoder evaluation.
- The autoencoder is trained by the checked-in script on all images, not a confirmed normal-only subset.
- The provisional threshold is validation-percentile based, on a split also used for model selection by the script.
- Dataset class imbalance is material; no local crab-pot labels exist, and ghost-net evaluation is synthetic-on-synthetic.
- Test independence is compromised by NMS test-subset comparison and confirmed exact background duplication across splits.
- Shipwreck source/site split is unverified, and dataset notes warn about overlapping retiles.
- YOLO’s app IoU 0.5 has not been evaluated on the complete test split; the saved full-split results use 0.7.
- No PR/F1 curves or calibrated-confidence evaluation were found in the saved final evaluation directory.
- Historic optimizer resolution, exact training image manifests, autoencoder epoch losses, and best epoch are unavailable.
- Dependencies are unpinned, and a fresh environment may behave differently.
- Live browser server health was unavailable during this audit; in-process AppTest passed.

## 12. Prioritized improvement roadmap

All recommendations below are future work. No implementation is included in this investigation.

### A. Critical technical corrections

| Priority | Issue and why it matters | Recommended improvement | Files | Retraining? | Risk to existing results |
|---|---|---|---|---|---|
| A1 | Old results can remain attached to a newly selected image, making output/image identity ambiguous. | Clear prior analysis when upload bytes/name change; show a pending state until rerun. Add an AppTest for changing image A to B. | `app.py`, `tests/test_dashboard.py` | No | Low; UI state behavior changes, model outputs do not. |
| A2 | Exact duplicates and shared stems cross split boundaries; site-disjointness is unverified. | Build a new, provenance-grouped, exact/perceptual-deduplicated split in a separate location; preserve original dataset. | New audit/split tooling, `drishti.yaml` for the new split only, dataset documentation | Not for data audit; yes if training data changes | High for any newly measured metrics; retain old artifacts and label new results separately. |
| A3 | The test set was used for NMS comparison and is not fully untouched. | Mark current test results as development-exposed; select settings on validation, then evaluate once on a new independent holdout. | `docs/MODEL_EVALUATION.md`, `docs/LIMITATIONS.md`, future evaluation config | No for protocol; new training only if model changes | New reported metrics may differ; do not overwrite current results. |
| A4 | Checkpoint fallback can silently use a different-quality model while metrics describe the primary. | Surface the chosen checkpoint path/hash in UI and evaluation output; fail or explicitly require user confirmation when only fallback exists. | `app.py`, `src/inference.py`, `src/evaluate_models.py`, `README.md`, `docs/USER_GUIDE.md` | No | No current primary-result change; fallback behavior becomes explicit. |
| A5 | The old smoke report’s global wording conflicts with the later full-split evaluation; prior audit conflates mean with best loss. | Correct scope language and call the value “evaluation mean MSE”; state that historical minimum loss is unavailable. | `results/evaluation_report.md`, `MARINESCANAI_COMPLETE_PROJECT_AUDIT.md`, `docs/MODEL_EVALUATION.md` | No | No model change; improves scientific accuracy. |

### B. Dataset improvements

| Priority | Gap | Recommendation | Files/areas | Retraining? | Risk |
|---|---|---|---|---|---|
| B1 | One exact background duplicate crosses all splits; filename stems overlap. | Add read-only checksum and perceptual-near-duplicate reports; group by original source/site before creating future splits. Never rewrite the supplied dataset in place. | New dataset audit script/report; derived dataset metadata | No for audit; yes if new training split is used | New metrics are not comparable without clearly labeled protocol. |
| B2 | No verified site/sequence IDs; the dataset card says the audit is pending. | Recover provenance/group IDs from source surveys or upstream manifests; if unavailable, mark site-disjoint validation impossible and obtain new site-level data. | Dataset provenance docs/config | No if only documenting; yes for training on new data | Future evaluation may differ materially. |
| B3 | No crab-pot annotation exists locally; source says a separate 1,200-image set was used as hard negatives for the shipped model. | Preserve source/license proof and a versioned manifest of any authorized supplemental training data. Do not infer this model’s exact exposure from the README alone. | Dataset card/provenance record, training manifest | Only if adding examples and training | Could alter class behavior and metrics. |
| B4 | Image dimensions vary and autoencoder resizes directly to square. | Quantify aspect-ratio effects; consider letterbox/pad consistently in a future experiment and use matched preprocessing in training, validation, and inference. | `src/train_autoencoder.py`, `src/inference.py`, evaluator | Likely yes for a changed preprocessing regime | Existing threshold and MSE results become invalid for the changed pipeline. |

### C. Model evaluation improvements

| Priority | Gap | Recommendation | Files | Retraining? | Risk |
|---|---|---|---|---|---|
| C1 | Full-split YOLO metrics use IoU 0.7, while app uses 0.5. | Evaluate the app configuration on a fresh holdout and keep validator settings explicit. | `src/evaluate_models.py`, evaluation docs | No | New metric values differ; preserve dated outputs. |
| C2 | No saved PR/F1 curves or deployment-confidence confusion matrix were found. | Save PR, recall, F1, and confusion outputs at both validator and chosen operating points; report confidence and IoU explicitly. | `src/evaluate_models.py`, `docs/MODEL_EVALUATION.md` | No | No weight change; test reuse must be avoided. |
| C3 | Confidence has not been calibrated. | Describe it as a model score; if probability semantics are needed, fit/evaluate calibration on a separate validation set. | Evaluation code/docs/UI | No for wording; no model retraining for post-hoc calibration, but calibration data required | Calibrated outputs are new results and must not be conflated with raw scores. |
| C4 | Evaluation provenance is incomplete for autoencoder and dataset. | Record both checkpoint hashes, dataset manifest/hash, package versions, device, and exact CLI arguments in each new result directory. | `src/evaluate_models.py`, result schema | No | No change to model, but improves reproducibility. |

### D. Autoencoder methodology improvements

| Priority | Gap | Recommendation | Files/areas | Retraining? | Risk |
|---|---|---|---|---|---|
| D1 | Mixed objects/background are used; “normal-only” training is not established. | Decide whether objective is reconstruction triage or anomaly detection. For anomaly detection, obtain a curated, label-verified normal-only training set and labeled evaluation cases. | `src/train_autoencoder.py`, dataset metadata, methodology | Yes for a normal-only model | High; do not replace current checkpoint or metrics. |
| D2 | The p95 threshold uses validation with no anomaly labels and may reuse checkpoint-selection data. | Use an independent, normal-only calibration set for a specified false-review operating target; evaluate on a separate labeled anomaly holdout and report uncertainty. | `src/calibrate_anomaly.py`, evaluation scripts/docs | No for recalibrating existing model; retrain only if objective/data change | New threshold changes review flags; keep old threshold as historical. |
| D3 | Historical training curves and best epoch are missing. | For any future training, save per-epoch train/validation losses, checkpoint hash, optimizer state/config, and selected epoch to a run-specific folder. | `src/train_autoencoder.py` | Only if a future training run occurs | No effect on current checkpoint if output path is separate. |

### E. Backend improvements

| Priority | Gap | Recommendation | Files | Retraining? | Risk |
|---|---|---|---|---|---|
| E1 | Fixed output paths can overwrite model or calibration artifacts. | Require an explicit run-specific output directory and refuse overwrite by default; make checkpoint writing atomic. | `src/train_autoencoder.py`, `src/calibrate_anomaly.py`, `src/evaluate_autoencoder.py` | No for code changes; training itself only when explicitly requested | Low if defaults preserve current files. |
| E2 | Session state retains image bytes/results without an explicit cap or cleanup. | Set upload size/dimension limits, clear replaced outputs, and define cache/session lifetime. | `app.py`, `src/inference.py`, tests | No | Low; bounds accepted inputs and resource use. |
| E3 | Threshold control differs between pages. | Store a single active threshold in session state or label the page-level override as local and display its effect consistently. | `app.py`, `tests/test_dashboard.py` | No | Low; changes UI review behavior only. |
| E4 | Runtime/device and data provenance are not consistently saved. | Emit a structured run manifest for every evaluation and model load. | `src/evaluate_models.py`, `src/inference.py` | No | None to model weights; adds metadata. |

### F. Frontend improvements

| Priority | Gap | Recommendation | Files | Retraining? | Risk |
|---|---|---|---|---|---|
| F1 | The UI can display prior-image output beside a new upload. | Resolve with A1 and show a result filename/hash near every result/download. | `app.py`, `tests/test_dashboard.py` | No | Low. |
| F2 | Confidence percentage can be mistaken for calibrated probability; anomaly page title can overstate classification. | Use “YOLO model confidence score (not calibrated)” and reinforce that reconstruction error is only a review signal. | `app.py`, `docs/USER_GUIDE.md`, `docs/METHODOLOGY.md` | No | None to model outputs. |
| F3 | Responsive layout and DOM-specific CSS were not browser-verified. | Test desktop/tablet/mobile widths against a running app and supported Streamlit/browser versions; adjust only after observing overflow. | `app.py`, UI tests | No | Visual-only. |
| F4 | Saved evaluation chart colors differ from official palette. | Align plot colors with app palette. | `src/evaluate_models.py` | No | Visual-only; metric data unchanged. |

### G. Performance improvements

| Priority | Gap | Recommendation | Files/areas | Retraining? | Risk |
|---|---|---|---|---|---|
| G1 | Single-image warm latency is low, but cold CUDA startup varies; concurrency and full memory profile are unknown. | Capture stage timings and total GPU/CPU/RAM under representative multi-session use before optimizing. | Benchmark harness, app telemetry (opt-in) | No | No model-result change. |
| G2 | Per-session uploaded bytes and arrays may accumulate across sessions. | Bound upload size and clear obsolete session results; measure memory under repeated uploads. | `app.py`, `src/inference.py`, tests | No | Low. |
| G3 | Fresh installs are not locked to tested versions. | Publish tested Python/dependency constraints and separate CPU/CUDA installation guidance or lock files after choosing supported targets. | `requirements.txt`, install docs | No | Environment changes may affect runtime; re-run tests on each supported combination. |

## 13. Questions that remain unanswered

1. What exact image manifest and dataset revision produced each YOLO checkpoint? Were the access-gated crab-pot hard negatives present in the primary run?
2. Did the two 2-epoch runs without `results.csv` complete, and what checkpoints or logs were originally produced?
3. Which optimizer did Ultralytics resolve from `optimizer: auto` during the 30-epoch run, and which Ultralytics version executed it?
4. What GPU model and driver were used during training, rather than the later documented evaluation?
5. What are the autoencoder’s actual per-epoch train/validation losses, selected epoch, and historical number of training images?
6. Was the autoencoder checkpoint selected with this exact checked-in training script, or was it produced by another revision?
7. What source-site/survey identifiers group shipwreck and background tiles? Can the dataset be split by those groups?
8. Were the repeated synthetic sample stems generated from common templates/seeds, and do any near-duplicate source images cross splits?
9. Why does the current benchmark MSE differ slightly from the historical one-image report, and are saved values reproducible across CPU/GPU and deterministic settings?
10. What is the app’s total VRAM/CPU/RAM profile under concurrent users and repeated large uploads?
11. Does the current live Streamlit server need to be started for an actual browser viewport and download-payload test? The shared URLs were unavailable during this audit.

## 14. Files recommended for future modification

No implementation was made. If approved, prioritize:

- `app.py` — clear stale result state on upload change; clarify active threshold and confidence; bounded session/upload handling; responsive browser validation.
- `src/inference.py` — explicit checkpoint identity and input size/dimension validation where appropriate.
- `src/evaluate_models.py` — evaluation manifests, saved PR/F1 outputs, operating-point confusion matrix, app-IoU evaluation, palette consistency, and unique output protection.
- `src/train_autoencoder.py` — run-specific checkpoint output and loss-history/selection metadata.
- `src/calibrate_anomaly.py` — independent calibration provenance, checkpoint/data hashes, and overwrite protection.
- `src/evaluate_autoencoder.py` — run-specific output path and avoid import-time filesystem creation.
- `tests/test_dashboard.py` and `tests/test_inference.py` — changed-upload state, result identity, threshold consistency, download payload validity, and resource limits.
- `drishti.yaml` and a **separate derived dataset manifest/config** — only after a grouped, deduplicated split is created; do not edit the original dataset in place.
- `requirements.txt` and installation documentation — tested version bounds/lock strategy.
- `results/evaluation_report.md`, `MARINESCANAI_COMPLETE_PROJECT_AUDIT.md`, and `docs/MODEL_EVALUATION.md` — correct stale scope and distinguish measured validation mean from unavailable training minimum.

## Verification commands and integrity confirmation

Executed during this audit:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

Results:

- **Tests:** 10 passed in 16.618 seconds. Streamlit emitted a bare-mode `ScriptRunContext` warning; the AppTest itself passed.
- **Dependency consistency:** `No broken requirements found.`
- **Dataset:** Read-only scan of the three local splits, labels, dimensions, and duplicate content; no dataset files were written.
- **Inference:** One-image YOLO/autoencoder load and timing checks; no full-split evaluation was rerun.
- **Browser:** Existing shared pages reported unreachable Streamlit health endpoints; no persistent server was launched.

Integrity and change scope:

- No model was retrained.
- No checkpoint was modified.
- No dataset image, label, or configuration file was modified.
- No Git commit or push occurred; the inspected checkout has no Git remote configured.
- No existing functionality was intentionally removed.
- This task adds only `MARINESCANAI_TECHNICAL_IMPROVEMENT_REPORT.md`. The working tree already had unrelated modified/untracked project files at audit start; those were left untouched.
