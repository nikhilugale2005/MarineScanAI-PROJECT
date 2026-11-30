# MarineScanAI Project Architecture

## Overall system

![Overall architecture](project_architecture.png)

The Streamlit app accepts a single sonar image or a folder of images. For each image, YOLOv8 and the convolutional autoencoder run as independent inference paths: YOLOv8 returns object classes, confidence scores, and boxes; the autoencoder returns a grayscale reconstruction, pixelwise absolute error, and scalar MSE. Transparent review triggers route each result either to a flagged or normal inspection queue; model outputs are never combined into a score. A reviewer records a confirmed, rejected, or uncertain decision, which is persisted with the scan measurements in the local SQLite database. Images and generated output files remain temporary and can be exported from the active session.

## YOLO object-detection workflow

![YOLO workflow](diagrams/yolo_workflow.png)

Input handling normalizes the uploaded image to RGB for Ultralytics inference. Image size is 640; confidence is user-adjustable and app NMS IoU is 0.5. The detector output is visualized and also rendered as a coordinate/confidence table. A confidence below 0.50 is surfaced as a human-review reason; confidence is not an anomaly score.

## Autoencoder encoder-decoder

![Autoencoder architecture](diagrams/autoencoder_architecture.png)

The autoencoder input is `1×128×128`. Four stride-2 convolutions with ReLU reduce spatial resolution while increasing channels; four transposed-convolution layers restore the original size, with a final Sigmoid output. It is trained with image reconstruction MSE. Large pixel differences are highlighted in an error map, but the model has no supervised debris output.

## Combined inference pipeline

![Combined inference pipeline](diagrams/combined_inference_pipeline.png)

The detector and reconstruction branch share the uploaded image only. Their measurements are kept separate in result cards and review text. Exceeding the reconstruction cutoff does not change YOLO labels or confidence.

## Human-review workflow

![Human-review workflow](diagrams/human_review_workflow.png)

Review is suggested when no boxes are returned at the configured confidence, one or more box confidences are below 0.50, or MSE exceeds the provisional cutoff. `Review First` and `Review` results are flagged; `No Model Flag` results stay in the normal queue and remain available for human inspection. Inspection Queue separately classifies YOLO confidence as Low (<0.50), Medium (0.50–<0.75), or High (≥0.75), and reconstruction error as Normal (<0.5T), Medium (0.5T–T), or High (>T), where T is the batch threshold. It orders all records High, Medium, then Low; pending or failed records and high reconstruction error receive High priority, and only High YOLO confidence with Normal reconstruction error receives Low priority. These are reasons to inspect the image, not diagnoses or probabilities. Reviewer decisions are `Confirmed`, `Rejected`, or `Uncertain`; the decision and notes are stored with the scan record in SQLite.

## Data flow summary

```mermaid
flowchart TD
    A[Upload sonar image or folder] --> B[Validate and stage image]
    B --> C[Run YOLO independently]
    B --> D[Run autoencoder independently]
    C --> E[Object boxes and confidence]
    D --> F[Reconstruction, MSE, and error heatmap]
    E --> G{Review triggers}
    F --> G
    G -->|Trigger found| H[Flag for review]
    G -->|No trigger| I[Normal queue]
    H --> J[Human inspection]
    I --> J
    J --> K[Confirmed / Rejected / Uncertain]
    K --> L[(Save scan and review record in SQLite)]
    L --> M[Export results]
```

The SQLite record contains scan measurements, model hashes, review category, reviewer decision, and notes. Uploaded image bytes and generated images are session-temporary; use the CSV, JSON, or ZIP exports to retain those files.
