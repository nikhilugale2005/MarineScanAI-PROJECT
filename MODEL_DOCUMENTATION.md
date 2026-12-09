# MarineScanAI Model Documentation

## Sonar YOLOv8

Checkpoint: `models/yolov8_best.pt`

Current checkpoint hash: `e09286d2ef11b3019ba940295c0b0df1cfcdc470456d896e86870b0dd70b0b4a`

Historical evaluation hash: `3d02be382d82f6e29cbf456d2bca6a9bd1a06d06d26aec8425266fd8cca8e6d8`

The saved report metrics are historical and do not verify the current checkpoint.

## Sonar autoencoder

Runtime checkpoint: `models/sonar_autoencoder_v2_20261208.pth`

Threshold: `0.020408369880169624`, provisional 95th percentile on 630 validation images. It is not a calibrated anomaly or hazard probability.

No anomaly ground-truth labels are available.

## AI4Shipwrecks U-Net

Checkpoint: `models/shipwreck_unet.pth`

Held-out test: precision 0.043013, recall 0.655393, Dice 0.080727, IoU 0.042061.

Weak performance means the mask is exploratory/human-review evidence.

## Camera models

- `seaclear_camera_yolo.pt`
- `camera_deeplabv3.pth`
- `camera_resnet18.pth`
- `camera_efficientnet_b0.pth`

These models are camera-trained and are not valid sonar evidence without domain validation.
