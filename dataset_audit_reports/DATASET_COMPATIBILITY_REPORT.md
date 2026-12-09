# Phase 1 Dataset Compatibility Report

## Compatibility rules

Datasets are only compatible when modality, coordinate/frame, label format, class taxonomy, split, and license/rights are compatible.

## Compatibility matrix

| Dataset | Modality | Annotation | Safe reuse | Status |
|---|---|---|---|---|
| DRISHTI | SSS image | YOLO 5 classes | Sonar detection/autoencoder | VERIFIED; leakage review needed |
| AI4Shipwrecks | SSS image/mask | Binary 0/1 | U-Net | VERIFIED official train/test |
| SubPipeMini | HF/LF SSS, Cam0, telemetry | YOLO/COCO, camera segmentation | Separate streams | Camera masks incompatible with SSS |
| SubPipeMini2 | HF/LF SSS, telemetry | YOLO/COCO | Separate stream | Cross-dataset overlap review |
| SeaClear | Underwater RGB | COCO 40 classes | Camera YOLO/DeepLab/classifiers | VERIFIED location split |
| SeaClear2.0 | Paired RGB/SSS | Numeric YOLO labels | Pair explorer only | Shared taxonomy not verified |
| NOAA RB1601 | XYZ soundings | Survey metadata | Bathymetry terrain | No sonar-image overlay |

## Explicit incompatibilities

### SubPipe camera masks vs sonar U-Net

`SubPipeMini/DATA/Segmentation/` contains GoPro Cam0 frames and indexed masks. It has 647 masks, dimensions 2704x1520, values 0/38, and zero matches to HF or LF sonar. It must not be used for sonar U-Net training.

### SeaClear2.0 labels

Camera labels use IDs 1/2/3. Sonar labels use ID 0. There is no local classes YAML. Numeric IDs must not be merged without upstream confirmation.

### NOAA terrain and sonar detections

NOAA XYZ coordinates are geographic and multibeam depths. They do not share source coordinates with source-pixel DRISHTI/SubPipe detections. Sonar boxes must not be overlaid onto NOAA terrain until a valid geotransform and spatial relationship are established.

### Marseille test split

Marseille test labels contain debris/ROV but no animal/plant supergroups. Camera metrics on that split cannot prove four-class generalization.

## Planned safe training use

- DRISHTI: YOLO and autoencoder, after duplicate/leakage policy.
- AI4Shipwrecks: U-Net with train-only validation.
- SeaClear: camera models using the existing location split.
- SubPipe: telemetry/pair exploration, not a model-fusion pipeline.
- SeaClear2.0: synchronized pair exploration only.
- NOAA: bathymetry reconstruction only.
