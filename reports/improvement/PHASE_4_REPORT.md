# Phase 4 - Shipwreck U-Net Improvement Report

## Status

Root-cause and evaluation audit complete. No retraining started.

## Verified weak performance

- Precision: 0.043013.
- Recall: 0.655393.
- Dice: 0.080727.
- IoU: 0.042061.

## Findings

- The existing checkpoint predicts substantial false-positive foreground.
- There is no internal validation split.
- Test is reserved for held-out evaluation.
- Empty masks and foreground masks are mixed in the test report.
- Threshold selection should occur only on validation data.

## Available safeguards

- Test remains separate in the training script.
- Training refuses to overwrite existing checkpoints.
- Evaluation reports checkpoint hash and test threshold.
- UI labels sigmoid masks as not calibrated probabilities.
