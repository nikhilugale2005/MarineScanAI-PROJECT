# Phase 5 - Camera AI Improvement Report

## Status

Fairness and scope audit complete. No camera retraining started.

## Verified findings

- Camera YOLO validation mAP@50 is weak at 0.046520.
- DeepLab validation mean IoU/Dice is 0.239997/0.279493.
- ResNet18 validation accuracy/macro-F1 is 0.588/0.353256.
- EfficientNet-B0 validation accuracy/macro-F1 is 0.6436/0.395024.
- Marseille test lacks animal/plant support.

## UI safeguards

- Camera models are explicitly labeled exploratory on sonar imagery.
- Camera evaluation already distinguishes location-disjoint validation/test records.
- Model outputs are not fused into sonar review scores.
