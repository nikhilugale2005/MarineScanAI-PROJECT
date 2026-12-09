# MarineScanAI Known Limitations

- No learned camera-sonar fusion.
- No SLAM or mosaicking.
- No current checkpoint-matching YOLO test report.
- No anomaly ground-truth labels.
- Weak U-Net test performance.
- Camera test support is incomplete for animal/plant classes.
- SQLite is host-local and not production-authenticated.
- Docker was not available for build verification.
- Complete suite combined model/AppTest runs can be memory-sensitive on the 6 GB GPU/host environment.
