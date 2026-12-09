# MarineScanAI - Phase 0 Model Audit

## Status labels

- **VERIFIED** - Direct source/report/checkpoint evidence.
- **NOT VERIFIED** - Insufficient evidence.
- **FAILED** - Report/checkpoint/provenance mismatch or weak measured result.
- **NEEDS INVESTIGATION** - Evidence exists but root cause is unresolved.

## Sonar YOLOv8

**Status:** FAILED provenance match; inference integration VERIFIED.

- Implementation: `src/inference.py`, `app.py`, Ultralytics.
- Training data: DRISHTI official train/val/test YAML.
- Configured classes: crab pot, submarine pipeline, shipwreck, ghost net, mine cylinder.
- Runtime input: 640px, NMS IoU 0.50.
- Runtime output: class, confidence, source-image bounding box, annotated PNG.
- Current checkpoint: `models/yolov8_best.pt`
- Current hash: `e09286d2ef11b3019ba940295c0b0df1cfcdc470456d896e86870b0dd70b0b4a`
- Matching run artifact: `runs/detect/runs/detect/shipwreck_experiment/weights/best.pt`
- Run configuration: YOLOv8n, 30 epochs, batch 8, 640px, GPU 0, AMP, workers 0, flip augmentation, mosaic 1.0, close mosaic 10, optimizer auto.
- Training history: 30 rows in `results.csv`.
- Saved 700-image test report:
  - Precision 0.712285
  - Recall 0.662486
  - mAP@50 0.655956
  - mAP@50-95 0.524320
- Saved report checkpoint hash: `3d02be382d82f6e29cbf456d2bca6a9bd1a06d06d26aec8425266fd8cca8e6d8`
- Per-class: pipeline 0.990728 mAP@50, shipwreck 0.379860, ghost net 0.995000, mine cylinder 0.258237; crab pot 0 instances.
- Critical mismatch: report checkpoint hash differs from current and matching run artifact.

**Investigation findings**

- The current checkpoint and run artifact are byte-identical.
- The saved report's checkpoint may come from an older run or copied artifact.
- Reproducibility of the saved metrics is not established.
- The test split contains no crab-pot examples.
- Synthetic ghost-net examples recur across DRISHTI split filenames and exact/synthetic examples may contaminate independence.

**Required next step:** evaluate the exact current checkpoint on test under a clearly recorded Ultralytics configuration and save a new report without tuning on test.

## Sonar autoencoder

**Status:** VERIFIED architecture/integration; anomaly performance NOT VERIFIED.

- Implementation: `src/models/autoencoder.py`, `src/inference.py`.
- Dataset: DRISHTI, preprocessing on 630 validation images.
- Architecture:
  - Encoder 1 -> 16 -> 32 -> 64 -> 128, 2x2 max pools.
  - Bottleneck 128x8x8 for 128x128 input.
  - Decoder 128 -> 64 -> 32 -> 16 -> 1, transposed convolutions.
  - Sigmoid output.
- Input: grayscale [0,1], 128x128.
- Output: reconstruction, MSE, absolute error map.
- Historical checkpoint: `models/sonar_autoencoder.pth`; current runtime checkpoint: `models/sonar_autoencoder_v2_20261208.pth`
- Hash: `307e3ccc0c5ea3490d168c10be2b08ad9eed40f4221f518f398e24f239c32f47`
- Historical threshold: `0.01457054503262043`; runtime threshold: `0.020408369880169624`
- Calibration: 95th percentile of 630 validation MSE scores.
- Mean/median MSE: 0.006298663679947259 / 0.005385626340284944.
- 32 images above threshold, 598 below.

**Limitations**

- No ground-truth anomaly labels.
- Accuracy, precision, recall, F1, PR-AUC, and anomaly AUC are NOT VERIFIED.
- Threshold is a provisional review flag.
- Training epoch history and best-checkpoint-selection record are incomplete.
- Reconstruction may favor intensity/background reconstruction rather than object semantics.

## AI4Shipwrecks U-Net

**Status:** VERIFIED trained/evaluated; FAILED weak performance.

- Implementation: `src/models/unet.py`, `src/segmentation.py`, `src/train_unet.py`, `src/evaluate_unet.py`.
- Dataset: AI4Shipwrecks.
- Training: 138 eligible official train images, excluding 3 undersized images.
- Test: 120 official test pairs.
- Architecture: 1-channel U-Net, base channels 16.
- Tile: 256x256, overlap 64.
- Loss: BCE plus Dice.
- Training: 20 epochs, batch 4, learning rate 0.0003, seed 42.
- Checkpoint: `models/shipwreck_unet.pth`
- Hash: `cb400bc31c5da4ec5155dffb06868164459561d726481219cca8df512684d899`
- Threshold: 0.50.
- Test precision: 0.04301255286811202.
- Test recall: 0.6553928189413828.
- Test Dice: 0.08072709464149615.
- Test IoU: 0.04206129019802789.
- Ground truth: 46 empty masks, 74 foreground masks.

**Root-cause investigation required**

- The checkpoint predicts false positives extensively on many images.
- No internal validation split was retained for threshold and hyperparameter selection.
- Empty-mask handling may contribute to whole-image false positives.
- The 256 tile and random/mask-aware crop behavior must be validated.
- Aggressive 64-pixel overlapping averaging may change effective boundary quality.
- Evaluation threshold 0.50 is not evidence of an optimal validation threshold.

## Camera YOLOv8n

**Status:** VERIFIED trained report; weak, camera-only, NEEDS INVESTIGATION for generalization.

- Dataset: SeaClear location-disjoint camera split.
- 40 fine COCO categories.
- Training run: 5 epochs, batch 8, 640px, pretrained root weights.
- Checkpoint: `models/seaclear_camera_yolo.pt`.
- Hash: `4fd0d5cadbf28728205da3466aa76416a86d3aa82cb66ea2995d185484ab2a6c`.
- Val metrics: precision 0.236046, recall 0.066419, mAP@50 0.046520, mAP@50-95 0.027986.
- Test metrics: precision 0.599486, recall 0.254628, mAP@50 0.304496, mAP@50-95 0.212665.

Running this model on sonar imagery is explicitly exploratory and is not a valid sonar prediction claim.

## Camera DeepLabV3+

**Status:** VERIFIED checkpoint/report; weak segmentation. Versioned retraining attempted on 2026-12-08 but did not complete.

- Backbone: MobileNetV3-Large.
- Classes: background, debris, animal, plant, ROV.
- Input: 288x512 RGB.
- Training: 600 images, 6 epochs.
- Checkpoint: `models/camera_deeplabv3.pth`.
- Hash: `4af24e3917a6c237bcf74243bd081db74a9b8c7aab854820a4a3dde14ab41d8e`.
- Val mean IoU/Dice: 0.239997/0.279493.
- Test mean IoU/Dice: 0.343315/0.378447.
- Per-class animal/plant/ROV performance is weak or absent in test/val.
- A candidate run using 1,200 train images, 400-image validation/test caps, and 10 epochs failed before its first epoch. Batch 8 returned a CUDA unknown error; batch 4 and batch 2 failed with CUDA out-of-memory errors in the first forward pass.
- No candidate checkpoint or evaluation report was created; the original checkpoint and historical metrics remain unchanged.

## ResNet18

**Status:** VERIFIED checkpoint/report; validation weak, test support incomplete.

- Dataset: SeaClear crop crops.
- Classes: debris, animal, plant, ROV.
- Training: 5,000 train crops, 6 epochs, weighted cross entropy.
- Checkpoint: `models/camera_resnet18.pth`.
- Hash: `223d98022f6ed458e73cbe6f206e2ca58efd119c4e2a738470006196939a0eb`.
- Val accuracy/macro F1: 0.588/0.353256.
- Test accuracy/macro F1: 0.9224/0.974344.
- Test is not four-class support; only debris/ROV have support.
- Versioned candidate: `models/camera_resnet18_v2_20261208.pth`, SHA-256 `ba79e8bc95989cc24265d78e47894830b1ff09e31b9994cf1479ec9c69bb4671`.
- Candidate training: 8,000 sampled train crops, 10 epochs, batch size 16, ImageNet-pretrained ResNet18, inverse-frequency weighted cross entropy, seed 42. Checkpoint selected at epoch 5 by validation macro-F1.
- Candidate validation (same 2,500-crop subset): accuracy/macro-F1 0.6680/0.372881, versus baseline 0.5880/0.353256. Candidate debris/animal F1 increased to 0.8165/0.5073; plant had only 13 validation crops and F1 0.0548. ROV F1 decreased from 0.2568 to 0.1129.
- Candidate Marseille test (2,500 crops; debris/ROV only): accuracy/macro-F1 0.7952/0.675771, versus baseline 0.9224/0.974344. ROV precision fell to 0.3099 while recall was 0.9821.
- Evaluation: `results/evaluations/camera_resnet18_v2_20261208.json`. This validation-selected candidate is not integrated because the validation gain is small and category trade-offs/test performance are worse.

## EfficientNet-B0

**Status:** VERIFIED checkpoint/report; validation weak, test support incomplete.

- Classes: debris, animal, plant, ROV.
- Training: 5,000 train crops, 6 epochs.
- Checkpoint: `models/camera_efficientnet_b0.pth`.
- Hash: `fa8e3c5d4dd118190f79818f04f47a7a5ca61c1c93cf261b1533ac7a2333cd8b`.
- Val accuracy/macro F1: 0.6436/0.395024.
- Test accuracy/macro F1: 0.9596/0.968706.
- Test lacks animal/plant support.

## CLAHE

**Status:** VERIFIED implementation; no trained model.

- OpenCV CLAHE on a copy.
- Clip limit 2.0, tile grid 8x8.
- Does not modify original or model inputs.

## Isolation Forest

**Status:** VERIFIED implementation; NOT VALIDATED fault detector.

- NumPy isolation forest, 48 trees in UI.
- Features: depth, altitude, z.
- UI cutoff: 0.62.
- No ground-truth fault labels or performance report.

## Paired observables and bathymetry

- SeaClear2.0 pairing: VERIFIED stem/box implementation, no fusion model.
- SubPipe timestamp matching: VERIFIED nearest timestamp implementation, tolerance configurable in code/UI but no fault-labeled evaluation.
- NOAA bathymetry: VERIFIED parsing/grid implementation, real XYZ data; no sonar geospatial relation.
- Learned fusion: NOT VERIFIED/NOT IMPLEMENTED.
- SLAM/mosaicking: NOT VERIFIED/NOT IMPLEMENTED.
- 3D sonar twin: VERIFIED illustrative implementation.
