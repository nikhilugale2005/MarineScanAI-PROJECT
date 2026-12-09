# MarineScanAI Phase 1 Report - Dataset Quality and Leakage Control

## Work completed

- Inspected existing Phase 1 dataset audit utilities and manifests.
- Added a reusable DRISHTI validation manifest builder.
- Added exact SHA-256 cross-split detection.
- Added DRISHTI filename stem overlap reporting.
- Added DRISHTI YOLO label pairing, class distributions, malformed-line, invalid-box, and out-of-bounds checks.
- Added DRISHTI and AI4Shipwrecks outputs to the Phase 1 summary and manifest writer.
- Fixed the Phase 1 manifest CLI's project-root import path.
- Added a synthetic unit test for DRISHTI cross-split stem/hash overlap.
- Regenerated Phase 1 manifests.
- Added dataset-quality, leakage, and compatibility reports.

## Files changed

- `src/dataset_manifests.py`
- `scripts/dataset_audit/build_phase1_manifests.py`
- `tests/test_dataset_manifests.py`
- `dataset_audit_reports/manifests/drishti_validation_manifest.json`
- `dataset_audit_reports/manifests/ai4shipwrecks_validation_manifest.json`
- `dataset_audit_reports/manifests/phase1_validation_summary.json`
- `dataset_audit_reports/DATASET_QUALITY_REPORT.md`
- `dataset_audit_reports/LEAKAGE_REPORT.md`
- `dataset_audit_reports/DATASET_COMPATIBILITY_REPORT.md`
- `reports/improvement/PHASE_1_REPORT.md`

No raw dataset files, model checkpoints, application UI, configuration, or dependencies were changed.

## Commands executed

```powershell
python -m unittest tests.test_dataset_manifests tests.test_dataset_qa tests.test_camera_data tests.test_sensor_fusion tests.test_bathymetry -v
python scripts\dataset_audit\build_phase1_manifests.py
python -m unittest discover -s tests -v
```

## Test results

- Targeted Phase 1 tests: 12 passed.
- Complete suite: 107 passed in 91.594 seconds.
- Test coverage includes the new DRISHTI manifest test.

## Dataset findings

### DRISHTI

- 3,875 train, 630 validation, 700 test image/label pairs.
- No missing or malformed YOLO label pairs.
- One train box is out of bounds.
- Crab-pot test support is zero.
- Train/val stem overlap: 124.
- Train/test stem overlap: 121.
- Val/test stem overlap: 120.
- All-three stem overlap: 120.
- One exact SHA-256 cross-split hash.
- Synthetic ghost-net filename stems appear across splits.

Status: `NEEDS_INVESTIGATION`.

### AI4Shipwrecks

- 141 train, 120 test, 25 terrain pairs.
- Zero train/test hash overlap.
- Zero train/test stem overlap.
- Binary masks and matching dimensions verified.
- Three train images are undersized for 256x256 training.

Status: `VERIFIED FOR PAIR/SPLIT SANITY`; redistribution rights remain unknown.

### SubPipe

- Mini and Mini2 manifests remain verified.
- SubPipeMini camera segmentation is Cam0 and unsuitable for SSS U-Net training.

Status: `VERIFIED INCOMPATIBILITY`.

### SeaClear

- 8,610 images and 31,555 COCO annotations.
- Location-disjoint split remains verified.
- Marseille test lacks animal/plant support.

Status: `VERIFIED SPLIT`; test metrics cannot represent four-class generalization.

### SeaClear2.0

- 491 paired stems.
- Separate numeric camera/sonar class IDs.
- No local shared class-name mapping.

Status: `NEEDS INVESTIGATION`.

### NOAA

- XYZ point cloud and XML metadata verified.
- CRS/datum and rights remain incomplete.

Status: `NEEDS INVESTIGATION`.

## Models trained or updated

No models were trained or updated.

## Dataset changes

No raw dataset or derived training split was changed.

## Remaining tasks

- Decode and compare exact/perceptual DRISHTI duplicates across splits.
- Investigate whether synthetic ghost-net stems represent identical content or intentional synthetic variants.
- Compare DRISHTI and SubPipeMini2 filenames/timestamps with image-level evidence.
- Create a train-only AI4Shipwrecks validation split before future U-Net tuning.
- Confirm SeaClear2.0 upstream class names.
- Confirm NOAA CRS, vertical datum, and metadata rights.
- Preserve test splits during future training phases.

## Phase 1 completion status

Phase 1 implementation and read-only validation are complete.

Stop point: do not start Phase 2 until the Phase 1 report is reviewed and approved.
