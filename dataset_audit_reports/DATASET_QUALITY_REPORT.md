# Phase 1 Dataset Quality Report

Generated: 2026-12-08

## Purpose

This report summarizes read-only Phase 1 validation added for dataset pairing, split integrity, class balance, invalid labels, and modality compatibility.

No raw dataset file was modified.

## DRISHTI

VERIFIED:

- 3,875 train images and labels.
- 630 validation images and labels.
- 700 test images and labels.
- No missing image/label pairs.
- No malformed YOLO label lines.
- No invalid/nonpositive YOLO box widths or heights.
- Crab-pot test support is zero.
- Test class instances: shipwreck 525, submarine pipeline 174, ghost net 120, mine cylinder 82.
- Train class instances: shipwreck 1,554, submarine pipeline 1,000, ghost net 900, mine cylinder 843.
- Validation class instances: shipwreck 544, submarine pipeline 147, ghost net 120, mine cylinder 93.

NEEDS INVESTIGATION:

- One normalized train box is out of bounds.
- 124 train/validation filename stems overlap.
- 121 train/test stems overlap.
- 120 validation/test stems overlap.
- 120 stems occur in all three splits.
- One exact SHA-256 file is shared across train/validation/test.
- 120 synthetic ghost-net stems occur in all three splits.
- The exact hash belongs to a background image named in test/train/val variants in the existing duplicate report.

## AI4Shipwrecks

VERIFIED:

- 141 train pairs.
- 120 test pairs.
- 25 terrain pairs.
- Train/test image hash overlap: zero.
- Train/test stem overlap: zero.
- Every image/mask pair has matching dimensions.
- Every mask contains only 0 and 1.
- Train empty-mask count: 54.
- Test empty-mask count: 46.
- Terrain empty-mask count: 25.
- Three undersized training images are below 256 px on one dimension.

NOT VERIFIED:

- License, citation, and redistribution rights.

## SubPipe

VERIFIED:

- SubPipeMini: 539 HF, 539 LF, 16,170 state rows.
- SubPipeMini2: 1,011 HF, 1,055 LF, 16,200 state rows.
- SubPipeMini segmentation masks are 2704x1520 RGB Cam0 frames.
- Mask pixel values are 0/38.
- Zero segmentation masks match SSS HF or LF stems.

FAILED:

- SubPipe camera segmentation must not be used as sonar U-Net data.

## SeaClear

VERIFIED:

- 8,610 COCO images.
- 31,555 annotations.
- Train 3,891, validation 1,278, test 3,441.
- Location split is site-disjoint.
- Test contains debris and ROV supergroups only.

FAILED:

- The Marseille test split must not be presented as four-class generalization evidence.

## SeaClear2.0

VERIFIED:

- 500 camera images.
- 513 sonar images.
- 491 paired stems.
- Camera labels have IDs 1/2/3.
- Sonar labels have ID 0.
- No local class-name mapping establishes a shared taxonomy.

NEEDS INVESTIGATION:

- Confirm upstream SeaClear2.0 class names before any fusion or cross-modal label merge.

## NOAA RB1601

VERIFIED:

- Point cloud and XML metadata files exist.
- XYZ format is three numeric longitude/latitude/depth columns.

NEEDS INVESTIGATION:

- Authoritative CRS and vertical datum.
- Survey metadata and redistribution terms.

## Added implementation

- `src/dataset_manifests.build_drishti_manifest()` builds:
  - split counts;
  - image/label stem correspondence;
  - YOLO class instance counts;
  - malformed and out-of-bounds label counts;
  - cross-split stem overlaps;
  - exact cross-split SHA-256 hashes.
- `write_phase1_manifests()` now emits:
  - `drishti_validation_manifest.json`;
  - `ai4shipwrecks_validation_manifest.json`;
  - updated `phase1_validation_summary.json`.
- `scripts/dataset_audit/build_phase1_manifests.py` now resolves the project root for direct CLI execution.
