# MarineScanAI Training Guide

No model retraining was performed during the completed improvement phases.

Existing commands:

```powershell
python scripts\train_yolo.py
python -m src.train_autoencoder
python -m src.calibrate_anomaly
python -m src.train_unet --epochs 20 --batch-size 4
python scripts\train_camera_yolo.py --epochs 10
python -m src.train_camera_deeplab --epochs 6
python -m src.train_camera_classifier --arch resnet18 --epochs 6
python -m src.train_camera_classifier --arch efficientnet_b0 --epochs 6
```

Any future GPU training should save versioned checkpoints and never overwrite existing artifacts.
