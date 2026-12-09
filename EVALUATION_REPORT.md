# MarineScanAI Evaluation Report

## Current verified status

- Sonar YOLO: saved historical metrics do not match the current checkpoint.
- Autoencoder: 630 validation MSE metrics; no anomaly accuracy.
- U-Net: weak held-out test precision/Dice/IoU.
- Camera YOLO/DeepLab: weak validation and/or limited test support.
- Camera classifiers: validation weak; Marseille test lacks animal/plant support.

## Metric rules

Do not combine validation and test metrics or present a test-split camera result as four-class proof.
