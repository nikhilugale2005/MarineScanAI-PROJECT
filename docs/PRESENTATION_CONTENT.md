# MarineScanAI Presentation Content (12 Slides)

## Slide 1 — Title
**MarineScanAI: Side-Scan Sonar Object Detection and Reconstruction Review**
- YOLOv8 + convolutional autoencoder + Streamlit.
- Presenter/course details to be filled in by the student.

**Speaker notes:** Introduce this as a human-review prototype using existing model checkpoints.

## Slide 2 — Problem statement
- Sonar images are noisy and difficult to inspect.
- Known object detection and unusual reconstruction behavior are related but distinct review tasks.
- A model output should support, not replace, expert inspection.

**Speaker notes:** Emphasize that the autoencoder does not classify debris.

## Slide 3 — Objectives
- Run trained YOLOv8 on sonar images.
- Show object classes, scores, and boxes.
- Reconstruct 128×128 grayscale images and quantify MSE.
- Surface provisional review prompts and export results.

**Speaker notes:** Both model branches are independent; no combined risk probability is created.

## Slide 4 — Dataset
- DRISHTI YOLO-format train/validation/test splits: 3,875 / 630 / 700 images.
- Five configured class IDs; local release has no crab-pot instances.
- Ghost-net examples are synthetic according to the dataset card.
- Dataset license: CC-BY-SA-4.0; preserve attribution.

**Speaker notes:** Mention pending site-disjoint audit and overlapping retiles as caveats.

## Slide 5 — System architecture
- Show `project_architecture.png`.
- Upload -> parallel detector and reconstruction paths -> review dashboard.

**Speaker notes:** Explain separate outputs and thresholds.

## Slide 6 — YOLOv8 implementation
- Existing YOLOv8n-family checkpoint; image size 640.
- Configured NMS IoU 0.5 in the application.
- Dashboard exposes confidence tuning and box table.
- Full test-split metrics are in slide 9.

**Speaker notes:** NMS subset comparison: 23 shipwreck images; at confidence 0.25, detections 35→32, matches remained 18, duplicate hits 1→0. This is limited.

## Slide 7 — Autoencoder implementation
- Four convolutional encoder stages; four transposed-convolution decoder stages.
- Grayscale 128×128 input; Sigmoid output.
- MSE and absolute-error heatmap.
- Threshold is a provisional 95th percentile of validation errors.

**Speaker notes:** MSE is not an anomaly probability; no labeled anomaly set is available.

## Slide 8 — Integrated dashboard
- Upload image and tune confidence/threshold.
- Inspect annotated detections, coordinates, reconstruction, heatmap/colorbar.
- Review prompts include no detections, low-confidence boxes, and high MSE.
- Download annotated and reconstructed images.

**Speaker notes:** Demonstrate with the known `wreckR_ship-410` test sample.

## Slide 9 — Experimental results
- Full 700-image test: P 0.712285, R 0.662486, mAP@50 0.655956, mAP@50–95 0.524320.
- Class mAP@50: submarine pipeline 0.990728; shipwreck 0.379860; ghost net 0.995000; mine cylinder 0.258237; crab pot N/A (zero test instances).
- Full 630-image autoencoder validation: mean MSE 0.00629866368; 32 images above provisional threshold 0.01457054503.

**Speaker notes:** Results and confusion matrix are saved in `results/evaluations/final_20261105/`. Clarify the confusion matrix’s confidence setting (0.001).

## Slide 10 — Limitations
- Mixed-class reconstruction training; no anomaly ground-truth labels.
- Shipwreck site separation not verified; test retiles overlap.
- Ghost net synthetic-only; crab pot absent from local test split.
- Dashboard is not validated for field use.

**Speaker notes:** Do not call high error “debris probability.”

## Slide 11 — Future scope
- Collect expert-labeled, site-disjoint sonar evaluation data.
- Validate anomaly threshold with labeled normal/anomaly examples.
- Evaluate operating points and class errors on independent survey data.
- Add reviewer feedback and deployment assessment.

**Speaker notes:** Future work requires data and protocol, not just model retraining.

## Slide 12 — Conclusion
- Demonstrated two complementary but independent sonar review tools.
- Measured full test-split detection and validation-split reconstruction behavior.
- Delivered an interactive dashboard and reproducible evaluation outputs.
- Human review remains essential.

**Speaker notes:** End with the limitations and invite questions.

## Demonstration instructions

1. From project root, activate `.venv` and run `python -m streamlit run app.py`.
2. Upload `drishti_dataset/test/images/wreckR_ship-410_png.rf.5dc8d3d148e5bcce1a56eeede74ef4c6.jpg`.
3. Keep confidence at 0.25 to reproduce the documented one-image benchmark context.
4. Click **Analyze sonar image**; show box/confidence, MSE, threshold, reconstruction, and heatmap scale.
5. Show the separate human-review text and click both download buttons.
6. Close by opening `docs/MODEL_EVALUATION.md` and the confusion-matrix image.

Capture a clean screenshot from the presentation machine before the talk; no dashboard screenshot is supplied as a verified artifact in this repository.

## Possible viva questions and answers

**Q: Does the autoencoder say whether an image contains debris?**  
A: No. It reports reconstruction error; the provisional cutoff is only a human-review prompt.

**Q: Why use two models?**  
A: YOLO provides supervised object classes and localization; the autoencoder provides an independent reconstruction signal.

**Q: What does mAP@50–95 mean?**  
A: Mean average precision averaged over IoU thresholds 0.50 through 0.95 in increments used by the Ultralytics evaluator.

**Q: Why is crab-pot performance N/A?**  
A: The local test release contains zero crab-pot instances.

**Q: Are ghost-net results field results?**  
A: No. The dataset card states ghost-net examples are synthetic.

**Q: Is the NMS IoU 0.5 proven optimal?**  
A: No. It reduced duplicate hits in a 23-image shipwreck subset while preserving 18 matches; broader evaluation is still needed.

**Q: What are the principal next steps?**  
A: Build site-disjoint, expert-labeled data, validate anomaly labels and threshold behavior, then evaluate on independent surveys.
