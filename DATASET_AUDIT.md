# MarineScanAI - Phase 0 Dataset Audit

## Status labels

- **VERIFIED** - Directly established by local manifests/source files.
- **NOT VERIFIED** - Missing source metadata or no direct evidence.
- **FAILED** - Evidence contradicts safe reuse or expected format.
- **NEEDS INVESTIGATION** - Direct evidence requires further validation.

## DRISHTI

- Modality: side-scan sonar YOLO.
- Location: `drishti_dataset/`.
- Verified splits: 3,875 train, 630 val, 700 test images/labels.
- Classes: five IDs 0-4.
- `crab_pot` test instances: 0.
- Ghost-net examples: locally reported synthetic.
- Filename stem overlaps:
  - train-val 124.
  - train-test 121.
  - val-test 120.
  - all three 120.
- Exact SHA-256 overlap across splits: one hash found across train/val/test.
- The exact matching stem output is dominated by synthetic `synth_ghost_net_*` names, plus several real-looking background stems.
- SubPipeMini2 timestamp overlap:
  - 847 HF stems.
  - 878 LF stems.
- Risk: NEEDS INVESTIGATION for image/scene identity and source leakage.

## AI4Shipwrecks

- Modality: grayscale sonar images and binary masks.
- Location: `datasets/AI4Shipwrecks/AI4Shipwrecks/`.
- Verified pairs:
  - train 141.
  - test 120.
  - extras/terrain 25.
- Empty masks: train 54, test 46, extras 25.
- Mask values: 0 and 1.
- Pair dimensions: matched.
- Train/test identical hashes: 0.
- Train/test filename stem overlap: 0.
- Three undersized train images: `DM_Wilson_18.png`, `Grecian_05.png`, `WP_Rend_03.png`.
- License/citation: NOT VERIFIED.
- Suitability for U-Net: VERIFIED; official train/test pairing exists.

## SubPipeMini

- Location: `datasets/SubPipeMini/SubPipeMini/DATA`.
- Modalities: 900 kHz HF, 455 kHz LF, GoPro Cam0, EstimatedState CSV.
- Verified:
  - 539 HF.
  - 539 LF.
  - 16,170 state rows.
- Candidate annotations: YOLO and COCO.
- Camera segmentation directory: VERIFIED camera modality, 647 masks, 2704x1520, values 0/38.
- Camera/sonar mask matches: zero to HF and LF.
- **FAILED reuse assumption:** camera segmentation masks must not train the sonar U-Net.
- License/source: NOT VERIFIED.

## SubPipeMini2

- Location: `datasets/SubPipeMini2/SubPipeMiniSSS/DATA`.
- Verified:
  - 1,011 HF images.
  - 1,055 LF images.
  - 16,200 state rows.
- 108 HF `.bpm` suffix files.
- DRISHTI stem overlap:
  - 847 HF.
  - 878 LF.
- Risk: NEEDS INVESTIGATION before cross-dataset comparisons or combined evaluation.
- `Segmentation/` sonar suitability: NOT VERIFIED/NOT PRESENT in the manifest as paired sonar masks.

## SeaClear Marine Debris

- Modality: underwater RGB.
- Location: `datasets/Seaclear Marine Debris Dataset/`.
- Verified 8,610 COCO images and 31,555 annotations.
- 40 fine categories.
- Site splits:
  - train: Bistrina/Slano, 3,891.
  - val: Lokrum/Jakljan, 1,278.
  - test: Marseille, 3,441.
- Supergroup counts:
  - train: debris/animal/plant/unknown/ROV.
  - val: debris/animal/plant/unknown/ROV.
  - test: debris/ROV only.
- **FAILED for four-class test claims:** Marseille lacks animal and plant support.
- Location-disjoint split is VERIFIED.
- Camera split generated for YOLO: `datasets_derived/seaclear_camera_yolo/`.

## SeaClear2.0

- Location: `datasets/sc2_marseilles_udod/sc2_marseilles_udod/`.
- Verified:
  - 500 camera.
  - 513 sonar.
  - 491 paired stems.
  - 9 camera-only.
  - 22 sonar-only.
- Camera valid boxes: 22,899 plus 494 edge-clamped.
- Sonar valid boxes: 1,048 plus 1 dropped zero-width box.
- Camera class IDs: 1,2,3.
- Sonar class IDs: 0 only.
- Shared `classes.yaml`: NOT VERIFIED.
- **FAILED assumption:** no common sensor taxonomy is established.
- Learned camera-sonar fusion: NOT VERIFIED/NOT IMPLEMENTED.

## NOAA RB1601

- Location:
  - `datasets/KingmanPalmyra_line_411.xyz.mb162`
  - `datasets/RB1601_Multibeam.xml`
- Modality: multibeam XYZ and XML metadata.
- Verified sample format: longitude, latitude, depth_m.
- CRS: implementation marks EPSG:4326 as provisional.
- Vertical datum: implementation text uses instantaneous sea level and is not authority-verified.
- License/source metadata: NEEDS INVESTIGATION through XML and local metadata archive.
- 3D sonar detections cannot be overlaid until a geographic relation is established.

## Dataset compatibility matrix

| Dataset pair | Safe direct combination? | Status |
|---|---|---|
| DRISHTI + AI4Shipwrecks | No labels/modalities remain separate | VERIFIED separation |
| DRISHTI + SubPipeMini2 | No until overlap/identity review | NEEDS INVESTIGATION |
| SubPipe sonar + SubPipe camera masks | No | FAILED/VERIFIED incompatible |
| SeaClear + SeaClear2.0 | Only as separate camera pair sources | NEEDS INVESTIGATION taxonomy |
| SeaClear + NOAA | No | FAILED incompatible modality |
| Sonar YOLO + NOAA terrain | No geographic relation | FAILED without transformation |

## Priority dataset actions

1. Add exact/near-hash manifests for DRISHTI train/val/test.
2. Quantify synthetic ghost-net duplication.
3. Compare DRISHTI/SubPipe timestamp identity beyond stems.
4. Preserve AI4Shipwrecks official test split and create validation from train only.
5. Verify SeaClear mapping and regenerate camera reports with all validation supports.
6. Confirm SeaClear2.0 class names upstream.
7. Confirm NOAA CRS, units, vertical datum, and survey metadata.
