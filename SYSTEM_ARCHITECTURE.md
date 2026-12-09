# MarineScanAI System Architecture

## Entry point

`app.py` is a module-level Streamlit application with sidebar session-state navigation.

## Core flows

Upload -> staging -> independent YOLO/autoencoder -> review categories -> SQLite -> Inspection Queue -> human decision -> history/export.

## Independent pipelines

- Sonar YOLO
- Sonar autoencoder
- U-Net
- Camera AI
- Sensor pairing/telemetry
- Bathymetry
- Illustrative 3D sonar

No learned fusion model connects these pipelines.
