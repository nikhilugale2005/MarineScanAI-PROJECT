# Complete dataset audit report

Audit generated: 2026-12-07T11:15:34.271023+00:00
Datasets root: `.\datasets`

> This audit is read-only. Source datasets and archives were not modified, moved, renamed, merged, or extracted.

## 1. Executive summary

- Logical dataset components discovered in `datasets/`: **8**.
- Readable extracted image files counted: **48,013**.
- Annotation instances counted (YOLO boxes/polygons, COCO/VOC objects, LabelMe shapes): **60,519**.
- Annotation files parsed: **3,222**.
- Candidate pixel-mask files: **1,580**.
- Distinct dataset/class combinations observed or configured: **48**.
- Exact duplicate extra copies: **7** in 2 groups.
- Suspected visual duplicate pairs: **5,867,701** at dHash Hamming distance <= 5.
- NOAA XYZ status: **parsed**; numeric records: **165,701**; multibeam XML status: **parsed**.
- Audit processing errors/warnings recorded: **0**.

Counts are computed from extracted files. Archives are reported separately and are not double-counted as another copy of their extracted images. DRISHTI, located outside `datasets/`, is included only as an external duplicate comparator when available.

## 2. Dataset inventory

| Dataset/component | Modality | Images | Annotation instances | Annotation files | Candidate masks | Classes | Formats | License finding |
|---|---|---:|---:|---:|---:|---:|---|---|
| SubPipeMini | side-scan sonar imagery; underwater camera imagery | 19408 | 1780 | 894 | 1294 | 2 | .jpg; .pbm | UNKNOWN |
| SubPipeMini2 | side-scan sonar imagery; underwater camera imagery | 18696 | 2742 | 1370 | 0 | 2 | .bpm; .jpg; .pbm | UNKNOWN |
| SeaClear Marine Debris Dataset | underwater camera imagery; underwater camera imagery (dataset README) | 8610 | 31555 | 1 | 0 | 40 | .jpg | UNKNOWN |
| SeaClear2.0 (sc2_marseilles_udod) | side-scan sonar imagery; underwater camera imagery; camera and sonar image directories | 1013 | 24442 | 957 | 0 | 4 | .jpg | UNKNOWN |
| AI4Shipwrecks | side-scan sonar imagery (dataset naming/context); candidate pixel masks; semantics require confirmation | 286 | 0 | 0 | 286 | 0 | .png | UNKNOWN |
| NOAA RB1601 bathymetry sample | multibeam XYZ soundings / bathymetric data; survey metadata | 0 | 0 | 0 | 0 | 0 |  | UNKNOWN |
| NOAA RB1601 XML metadata | survey metadata | 0 | 0 | 0 | 0 | 0 |  | UNKNOWN |
| NOAA RB1601 file-level metadata archive | survey metadata | 0 | 0 | 0 | 0 | 0 |  | UNKNOWN |

### Extracted content statistics

#### SubPipeMini

- Images: 19,408; unreadable: 0; pixel decode skipped for 0 images above 100 million pixels.
- Extensions: `{".jpg": 18330, ".pbm": 1078}`.
- Detected formats: `{"JPEG": 18330, "PPM": 1078}`.
- Modes/channels: `{"RGB": 19408}` / `{"RGB": 19408}`.
- Width range/mean: 1936–5000 / 2676.625; height range/mean: 500–1520 / 1429.512.
- Mean aspect ratio: 2.076; file size min/median/max: `{'min': 97829, 'max': 7500016, 'mean': 583588.7330482275, 'median': 314401.0}` bytes.
- Most common resolutions: `{"2704x1520": 16170, "1936x1216": 2160, "2500x500": 539, "5000x500": 539}`.

#### SubPipeMini2

- Images: 18,696; unreadable: 0; pixel decode skipped for 0 images above 100 million pixels.
- Extensions: `{".bpm": 108, ".jpg": 16630, ".pbm": 1958}`.
- Detected formats: `{"JPEG": 16630, "PPM": 2066}`.
- Modes/channels: `{"RGB": 18696}` / `{"RGB": 18696}`.
- Width range/mean: 1936–5000 / 2798.983; height range/mean: 500–1520 / 1400.293.
- Mean aspect ratio: 2.401; file size min/median/max: `{'min': 65452, 'max': 7500016, 'mean': 833125.6585900728, 'median': 247215.0}` bytes.
- Most common resolutions: `{"2704x1520": 16200, "2500x500": 1055, "5000x500": 1011, "1936x1216": 430}`.

#### SeaClear Marine Debris Dataset

- Images: 8,610; unreadable: 0; pixel decode skipped for 0 images above 100 million pixels.
- Extensions: `{".jpg": 8610}`.
- Detected formats: `{"JPEG": 8610}`.
- Modes/channels: `{"RGB": 8610}` / `{"RGB": 8610}`.
- Width range/mean: 1920–1920 / 1920.000; height range/mean: 1080–1080 / 1080.000.
- Mean aspect ratio: 1.778; file size min/median/max: `{'min': 69676, 'max': 1034527, 'mean': 218185.17839721256, 'median': 155541.0}` bytes.
- Most common resolutions: `{"1920x1080": 8610}`.

#### SeaClear2.0 (sc2_marseilles_udod)

- Images: 1,013; unreadable: 0; pixel decode skipped for 0 images above 100 million pixels.
- Extensions: `{".jpg": 1013}`.
- Detected formats: `{"JPEG": 1013}`.
- Modes/channels: `{"RGB": 1013}` / `{"RGB": 1013}`.
- Width range/mean: 668–1920 / 1285.966; height range/mean: 976–1080 / 1027.333.
- Mean aspect ratio: 1.224; file size min/median/max: `{'min': 123284, 'max': 504369, 'mean': 230496.07206317867, 'median': 154876}` bytes.
- Most common resolutions: `{"668x976": 513, "1920x1080": 500}`.

#### AI4Shipwrecks

- Images: 286; unreadable: 0; pixel decode skipped for 0 images above 100 million pixels.
- Extensions: `{".png": 286}`.
- Detected formats: `{"PNG": 286}`.
- Modes/channels: `{"L": 286}` / `{"grayscale": 286}`.
- Width range/mean: 1728–1728 / 1728.000; height range/mean: 13–18745 / 3479.794.
- Mean aspect ratio: 1.753; file size min/median/max: `{'min': 15521, 'max': 23878304, 'mean': 4250051.681818182, 'median': 2632260.5}` bytes.
- Most common resolutions: `{"1728x1926": 5, "1728x1927": 5, "1728x1863": 3, "1728x2152": 3, "1728x2476": 3, "1728x2620": 3, "1728x2646": 3, "1728x2648": 3, "1728x1445": 2, "1728x1757": 2}`.

#### NOAA RB1601 bathymetry sample

- Images: 0; unreadable: 0; pixel decode skipped for 0 images above 100 million pixels.
- Extensions: `{}`.
- Detected formats: `{}`.
- Modes/channels: `{}` / `{}`.
- Width range/mean: None–None / unknown; height range/mean: None–None / unknown.
- Mean aspect ratio: unknown; file size min/median/max: `{'min': None, 'max': None, 'mean': None, 'median': None}` bytes.
- Most common resolutions: `{}`.

#### NOAA RB1601 XML metadata

- Images: 0; unreadable: 0; pixel decode skipped for 0 images above 100 million pixels.
- Extensions: `{}`.
- Detected formats: `{}`.
- Modes/channels: `{}` / `{}`.
- Width range/mean: None–None / unknown; height range/mean: None–None / unknown.
- Mean aspect ratio: unknown; file size min/median/max: `{'min': None, 'max': None, 'mean': None, 'median': None}` bytes.
- Most common resolutions: `{}`.

#### NOAA RB1601 file-level metadata archive

- Images: 0; unreadable: 0; pixel decode skipped for 0 images above 100 million pixels.
- Extensions: `{}`.
- Detected formats: `{}`.
- Modes/channels: `{}` / `{}`.
- Width range/mean: None–None / unknown; height range/mean: None–None / unknown.
- Mean aspect ratio: unknown; file size min/median/max: `{'min': None, 'max': None, 'mean': None, 'median': None}` bytes.
- Most common resolutions: `{}`.

## 3. Archive inspection and extraction verification

### AI4Shipwrecks.zip (ZIP)

- Compressed size: 1216701275 bytes; member files: 572; directories: 11; uncompressed bytes: 1217779347.
- Internal images/annotations/metadata/docs: 572/0/0/0.
- Full ZIP member read/CRC status: **passed**.
- Extracted-content comparison: `{"status": "exact member-path/size/CRC match", "extracted_root": "AI4Shipwrecks/AI4Shipwrecks", "archive_prefix_components_stripped": 1, "archive_regular_file_count": 572, "extracted_file_count": 572, "matched_file_count": 572, "archive_members_missing_from_extraction": 0, "extracted_files_not_in_archive": 0}`.
- Structure sample: `["AI4Shipwrecks/", "AI4Shipwrecks/train/", "AI4Shipwrecks/train/images/", "AI4Shipwrecks/train/images/EB_Allen_01.png", "AI4Shipwrecks/train/images/EB_Allen_02.png", "AI4Shipwrecks/train/images/EB_Allen_03.png", "AI4Shipwrecks/train/images/EB_Allen_04.png", "AI4Shipwrecks/train/images/EB_Allen_05.png", "AI4Shipwrecks/train/images/EB_Allen_06.png", "AI4Shipwrecks/train/images/EB_Allen_07.png", "AI4Shipwrecks/train/images/EB_Allen_08.png", "AI4Shipwrecks/train/images/EB_Allen_09.png", "AI4Shipwrecks/train/images/EB_Allen_10.png", "AI4Shipwrecks/train/images/EB_Allen_11.png", "AI4Shipwrecks/train/images/EB_Allen_12.png", "AI4Shipwrecks/train/images/EB_Allen_13.png", "AI4Shipwrecks/train/images/EB_Allen_14.png", "AI4Shipwrecks/train/images/EB_Allen_15.png", "AI4Shipwrecks/train/images/EB_Allen_16.png", "AI4Shipwrecks/train/images/EB_Allen_17.png", "AI4Shipwrecks/train/images/EB_Allen_18.png", "AI4Shipwrecks/train/images/EB_Allen_19.png", "AI4Shipwrecks/train/images/EB_Allen_20.png", "AI4Shipwrecks/train/images/EB_Allen_21.png", "AI4Shipwrecks/train/images/EB_Allen_22.png", "AI4Shipwrecks/train/images/EB_Allen_23.png", "AI4Shipwrecks/train/images/EB_Allen_24.png", "AI4Shipwrecks/train/images/DM_Wilson_08.png", "AI4Shipwrecks/train/images/DM_Wilson_09.png", "AI4Shipwrecks/train/images/DM_Wilson_10.png"]`.

### sc2_marseilles_udod.zip (ZIP)

- Compressed size: 229617246 bytes; member files: 1970; directories: 5; uncompressed bytes: 234421317.
- Internal images/annotations/metadata/docs: 1013/957/0/0.
- Full ZIP member read/CRC status: **passed**.
- Extracted-content comparison: `{"status": "exact member-path/size/CRC match", "extracted_root": "sc2_marseilles_udod/sc2_marseilles_udod", "archive_prefix_components_stripped": 1, "archive_regular_file_count": 1970, "extracted_file_count": 1970, "matched_file_count": 1970, "archive_members_missing_from_extraction": 0, "extracted_files_not_in_archive": 0}`.
- Structure sample: `["sc2_marseilles_udod/", "sc2_marseilles_udod/camera_images/", "sc2_marseilles_udod/camera_images/00002.jpg", "sc2_marseilles_udod/camera_images/00015.jpg", "sc2_marseilles_udod/camera_images/00044.jpg", "sc2_marseilles_udod/camera_images/00045.jpg", "sc2_marseilles_udod/camera_images/00063.jpg", "sc2_marseilles_udod/camera_images/00078.jpg", "sc2_marseilles_udod/camera_images/00086.jpg", "sc2_marseilles_udod/camera_images/00088.jpg", "sc2_marseilles_udod/camera_images/00091.jpg", "sc2_marseilles_udod/camera_images/00093.jpg", "sc2_marseilles_udod/camera_images/00112.jpg", "sc2_marseilles_udod/camera_images/00117.jpg", "sc2_marseilles_udod/camera_images/00122.jpg", "sc2_marseilles_udod/camera_images/00134.jpg", "sc2_marseilles_udod/camera_images/00151.jpg", "sc2_marseilles_udod/camera_images/00164.jpg", "sc2_marseilles_udod/camera_images/00169.jpg", "sc2_marseilles_udod/camera_images/00183.jpg", "sc2_marseilles_udod/camera_images/00192.jpg", "sc2_marseilles_udod/camera_images/00204.jpg", "sc2_marseilles_udod/camera_images/00207.jpg", "sc2_marseilles_udod/camera_images/00224.jpg", "sc2_marseilles_udod/camera_images/00226.jpg", "sc2_marseilles_udod/camera_images/00240.jpg", "sc2_marseilles_udod/camera_images/00259.jpg", "sc2_marseilles_udod/camera_images/00276.jpg", "sc2_marseilles_udod/camera_images/00291.jpg", "sc2_marseilles_udod/camera_images/00299.jpg"]`.

### Seaclear Marine Debris Dataset.rar (RAR)

- Compressed size: 1711829309 bytes; member files: None; directories: None; uncompressed bytes: None.
- Internal images/annotations/metadata/docs: None/None/None/None.
- Inspection limitation/status: not inspectable: no RAR parser or 7-Zip/UnRAR/bsdtar executable is available; an extracted SeaClear folder is present, but archive-to-extraction equivalence cannot be verified.
- Structure sample: `[]`.

### SubPipeMini.zip (ZIP)

- Compressed size: 6078303615 bytes; member files: 21607; directories: 13; uncompressed bytes: 11690152958.
- Internal images/annotations/metadata/docs: 20702/894/11/0.
- Full ZIP member read/CRC status: **passed**.
- Extracted-content comparison: `{"status": "exact member-path/size/CRC match", "extracted_root": "SubPipeMini", "archive_prefix_components_stripped": 0, "archive_regular_file_count": 21607, "extracted_file_count": 21607, "matched_file_count": 21607, "archive_members_missing_from_extraction": 0, "extracted_files_not_in_archive": 0}`.
- Structure sample: `["SubPipeMini/", "SubPipeMini/config.yaml", "SubPipeMini/DATA/", "SubPipeMini/DATA/Acceleration.csv", "SubPipeMini/DATA/AngularVelocity.csv", "SubPipeMini/DATA/Depth.csv", "SubPipeMini/DATA/Altitude.csv", "SubPipeMini/DATA/ForwardDistance.csv", "SubPipeMini/DATA/EstimatedState.csv", "SubPipeMini/DATA/Pressure.csv", "SubPipeMini/DATA/Rpm.csv", "SubPipeMini/DATA/Temperature.csv", "SubPipeMini/DATA/WaterVelocity.csv", "SubPipeMini/DATA/Cam0_images/", "SubPipeMini/DATA/Cam0_images/1693574165.467.jpg", "SubPipeMini/DATA/Cam0_images/1693573934.380.jpg", "SubPipeMini/DATA/Cam0_images/1693573934.481.jpg", "SubPipeMini/DATA/Cam0_images/1693573934.614.jpg", "SubPipeMini/DATA/Cam0_images/1693573936.049.jpg", "SubPipeMini/DATA/Cam0_images/1693573936.249.jpg", "SubPipeMini/DATA/Cam0_images/1693573937.785.jpg", "SubPipeMini/DATA/Cam0_images/1693573938.185.jpg", "SubPipeMini/DATA/Cam0_images/1693573938.652.jpg", "SubPipeMini/DATA/Cam0_images/1693573939.587.jpg", "SubPipeMini/DATA/Cam0_images/1693573940.154.jpg", "SubPipeMini/DATA/Cam0_images/1693573940.722.jpg", "SubPipeMini/DATA/Cam0_images/1693573941.356.jpg", "SubPipeMini/DATA/Cam0_images/1693573943.859.jpg", "SubPipeMini/DATA/Cam0_images/1693573946.028.jpg", "SubPipeMini/DATA/Cam0_images/1693573946.529.jpg"]`.

### SubPipeMini2.zip (ZIP)

- Compressed size: 4945761374 bytes; member files: 20077; directories: 12; uncompressed bytes: 15598857737.
- Internal images/annotations/metadata/docs: 18588/1370/11/0.
- Full ZIP member read/CRC status: **passed**.
- Extracted-content comparison: `{"status": "exact member-path/size/CRC match", "extracted_root": "SubPipeMini2", "archive_prefix_components_stripped": 0, "archive_regular_file_count": 20077, "extracted_file_count": 20077, "matched_file_count": 20077, "archive_members_missing_from_extraction": 0, "extracted_files_not_in_archive": 0}`.
- Structure sample: `["SubPipeMiniSSS/", "SubPipeMiniSSS/config.yaml", "SubPipeMiniSSS/DATA/", "SubPipeMiniSSS/DATA/Acceleration.csv", "SubPipeMiniSSS/DATA/Altitude.csv", "SubPipeMiniSSS/DATA/AngularVelocity.csv", "SubPipeMiniSSS/DATA/Depth.csv", "SubPipeMiniSSS/DATA/EstimatedState.csv", "SubPipeMiniSSS/DATA/ForwardDistance.csv", "SubPipeMiniSSS/DATA/Pressure.csv", "SubPipeMiniSSS/DATA/Rpm.csv", "SubPipeMiniSSS/DATA/Temperature.csv", "SubPipeMiniSSS/DATA/WaterVelocity.csv", "SubPipeMiniSSS/DATA/Cam0_images/", "SubPipeMiniSSS/DATA/Cam0_images/1693572854.373.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572854.473.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572854.606.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572855.674.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572856.208.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572856.843.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572857.377.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572857.777.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572858.011.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572859.212.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572860.647.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572861.715.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572861.815.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572862.450.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572862.650.jpg", "SubPipeMiniSSS/DATA/Cam0_images/1693572862.750.jpg"]`.

### v1_file_metadata.tar.gz (TAR.GZ)

- Compressed size: 58557 bytes; member files: 167; directories: 0; uncompressed bytes: 3103273.
- Internal images/annotations/metadata/docs: 0/0/167/0.
- TAR.GZ member stream status: **passed; all regular members streamed**.
- Structure sample: `["CentralEquatorialPacific_RB1601_KingmanPalmyra_line_401tran.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_402tran.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_403tran.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_404tran.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_406tran.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_407tran.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_410tran.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_411.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_412.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_415.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_416.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_417.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_418.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_420.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_421.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_422.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_423.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_424.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_425.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_426.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_427.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_428.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_429.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_430.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_431.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_432.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_433.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_434.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_435.all_metadata.xml", "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_436.all_metadata.xml"]`.

## 4. Annotation, class, and mask audit

### SubPipeMini

- Annotation formats: `{"YOLO TXT files": 892, "COCO JSON files": 2, "Pascal VOC XML files": 0, "LabelMe JSON files": 0}`.
- YOLO instances: 890 (boxes: 890; polygon labels: 0); empty label files: 0; malformed lines: 2; invalid coordinates: 0.
- YOLO observed class counts by ID: `{"0": 890}`; configured/observed class names: `{"0": "class_0"}`.
- Readable images with nonempty YOLO labels: 967 / 19,408.
- COCO `coco_format.json`: 539 images, 435 annotations, 1 categories, 0 segmentation annotations, 0 missing image references, 2 invalid boxes.
- COCO `coco_format.json`: 539 images, 455 annotations, 1 categories, 0 segmentation annotations, 0 missing image references, 1 invalid boxes.
- Candidate masks: 1,294; pairs by basename stem: 560; unpaired: 734; empty: 18; binary/two-value: 647; multi-value: 647.
- Pixel values observed across candidate masks: `[0, 38, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240]`.

### SubPipeMini2

- Annotation formats: `{"YOLO TXT files": 1368, "COCO JSON files": 2, "Pascal VOC XML files": 0, "LabelMe JSON files": 0}`.
- YOLO instances: 1,423 (boxes: 1,423; polygon labels: 0); empty label files: 0; malformed lines: 2; invalid coordinates: 0.
- YOLO observed class counts by ID: `{"0": 1423}`; configured/observed class names: `{"0": "class_0"}`.
- Readable images with nonempty YOLO labels: 1,377 / 18,696.
- COCO `coco_format.json`: 903 images, 593 annotations, 1 categories, 0 segmentation annotations, 0 missing image references, 3 invalid boxes.
- COCO `coco_format.json`: 1,055 images, 726 annotations, 1 categories, 0 segmentation annotations, 0 missing image references, 2 invalid boxes.
- Candidate masks: 0; pairs by basename stem: 0; unpaired: 0; empty: 0; binary/two-value: 0; multi-value: 0.
- Pixel values observed across candidate masks: `[]`.

### SeaClear Marine Debris Dataset

- Annotation formats: `{"YOLO TXT files": 0, "COCO JSON files": 1, "Pascal VOC XML files": 0, "LabelMe JSON files": 0}`.
- YOLO instances: 0 (boxes: 0; polygon labels: 0); empty label files: 0; malformed lines: 0; invalid coordinates: 0.
- YOLO observed class counts by ID: `{}`; configured/observed class names: `{}`.
- Readable images with nonempty YOLO labels: 0 / 8,610.
- COCO `dataset.json`: 8,610 images, 31,555 annotations, 40 categories, 31,555 segmentation annotations, 0 missing image references, 0 invalid boxes.
- Candidate masks: 0; pairs by basename stem: 0; unpaired: 0; empty: 0; binary/two-value: 0; multi-value: 0.
- Pixel values observed across candidate masks: `[]`.

### SeaClear2.0 (sc2_marseilles_udod)

- Annotation formats: `{"YOLO TXT files": 957, "COCO JSON files": 0, "Pascal VOC XML files": 0, "LabelMe JSON files": 0}`.
- YOLO instances: 24,442 (boxes: 24,442; polygon labels: 0); empty label files: 0; malformed lines: 0; invalid coordinates: 495.
- YOLO observed class counts by ID: `{"0": 1049, "1": 24, "2": 18966, "3": 4403}`; configured/observed class names: `{"0": "class_0", "1": "class_1", "2": "class_2", "3": "class_3"}`.
- Readable images with nonempty YOLO labels: 1,008 / 1,013.
- Candidate masks: 0; pairs by basename stem: 0; unpaired: 0; empty: 0; binary/two-value: 0; multi-value: 0.
- Pixel values observed across candidate masks: `[]`.

### AI4Shipwrecks

- Annotation formats: `{"YOLO TXT files": 0, "COCO JSON files": 0, "Pascal VOC XML files": 0, "LabelMe JSON files": 0}`.
- YOLO instances: 0 (boxes: 0; polygon labels: 0); empty label files: 0; malformed lines: 0; invalid coordinates: 0.
- YOLO observed class counts by ID: `{}`; configured/observed class names: `{}`.
- Readable images with nonempty YOLO labels: 0 / 286.
- Candidate masks: 286; pairs by basename stem: 286; unpaired: 0; empty: 125; binary/two-value: 286; multi-value: 0.
- Pixel values observed across candidate masks: `[0, 1]`.

### NOAA RB1601 bathymetry sample

- Annotation formats: `{"YOLO TXT files": 0, "COCO JSON files": 0, "Pascal VOC XML files": 0, "LabelMe JSON files": 0}`.
- YOLO instances: 0 (boxes: 0; polygon labels: 0); empty label files: 0; malformed lines: 0; invalid coordinates: 0.
- YOLO observed class counts by ID: `{}`; configured/observed class names: `{}`.
- Readable images with nonempty YOLO labels: 0 / 0.
- Candidate masks: 0; pairs by basename stem: 0; unpaired: 0; empty: 0; binary/two-value: 0; multi-value: 0.
- Pixel values observed across candidate masks: `[]`.

### NOAA RB1601 XML metadata

- Annotation formats: `{"YOLO TXT files": 0, "COCO JSON files": 0, "Pascal VOC XML files": 0, "LabelMe JSON files": 0}`.
- YOLO instances: 0 (boxes: 0; polygon labels: 0); empty label files: 0; malformed lines: 0; invalid coordinates: 0.
- YOLO observed class counts by ID: `{}`; configured/observed class names: `{}`.
- Readable images with nonempty YOLO labels: 0 / 0.
- Candidate masks: 0; pairs by basename stem: 0; unpaired: 0; empty: 0; binary/two-value: 0; multi-value: 0.
- Pixel values observed across candidate masks: `[]`.

### NOAA RB1601 file-level metadata archive

- Annotation formats: `{"YOLO TXT files": 0, "COCO JSON files": 0, "Pascal VOC XML files": 0, "LabelMe JSON files": 0}`.
- YOLO instances: 0 (boxes: 0; polygon labels: 0); empty label files: 0; malformed lines: 0; invalid coordinates: 0.
- YOLO observed class counts by ID: `{}`; configured/observed class names: `{}`.
- Readable images with nonempty YOLO labels: 0 / 0.
- Candidate masks: 0; pairs by basename stem: 0; unpaired: 0; empty: 0; binary/two-value: 0; multi-value: 0.
- Pixel values observed across candidate masks: `[]`.

Mask pairing uses matching filename stems as a candidate check only. It does not prove that the mask is for the same modality, split, or semantic task. In particular, camera segmentation masks must not be treated as sonar masks without direct verification.

## 5. Dataset-specific findings

- **SubPipeMini / SubPipeMini2:** directory and config evidence identifies camera streams, high/low-frequency side-scan sonar folders, segmentation-related content where present, and timestamped sensor CSVs including depth, altitude, estimated state, pressure, acceleration, angular velocity, temperature, water velocity, and RPM. The `image` and `timestamp` CSV columns provide synchronization candidates; timestamps/calibration and actual pairs must be validated before fusion or SLAM.
- **SeaClear Marine Debris Dataset:** local README identifies 8,610 ROV camera images, five field locations, 40 categories, and COCO detection/instance-segmentation annotations. The local annotation JSON is parsed independently; the dataset is camera imagery, not sonar.
- **SeaClear2.0:** extracted tree separates `camera_images`, `camera_labels`, `sonar_images`, and `sonar_labels`; label text is parsed as YOLO where structurally valid. Numeric class IDs without a local mapping remain unnamed.
- **AI4Shipwrecks:** official-looking `train`, `test`, and `extras/terrain` layout is preserved. Candidate label images are counted and pixel-inspected; matching stems alone do not prove semantic mask validity. No dataset split was modified.
- **NOAA RB1601:** supplied XYZ sample is parsed as whitespace-separated numeric rows. Column count and numeric ranges are reported without assigning axis meanings or units unless metadata directly documents them.

## 6. NOAA bathymetry and metadata

- XYZ: `datasets/KingmanPalmyra_line_411.xyz.mb162`; status `parsed`; numeric rows `165,701`; column counts `{"3": 165701}`; non-finite rows `0`; column ranges `{"1": {"min": -162.7676854, "max": -162.5532811}, "2": {"min": 9.8418356, "max": 10.0477791}, "3": {"min": -4994.51, "max": -4346.24}}`.
- XML: `datasets/RB1601_Multibeam.xml`; status `parsed`; coordinate evidence `["EPSG:4326"]`; CRS interpretation: An explicit EPSG identifier was found in the selected XML metadata..
- Matching line-411 TAR.GZ sidecar: `{"member_name": "CentralEquatorialPacific_RB1601_KingmanPalmyra_line_411.all_metadata.xml", "status": "parsed", "fields": {"title": ["Raw Kongsberg Maritime EM122 multibeam echosounder - Kongsberg multibeam bathymetry data for the U.S. central Equatorial Pacific margin."], "begtime": ["105643"], "endtime": ["120141"], "westbc": ["-162.73557"], "eastbc": ["-162.58440"], "northbc": ["9.98421"], "southbc": ["9.90542"], "latres": ["0.000005"], "longres": ["0.000005"], "geogunit": ["Decimal degrees"], "horizdn": ["WGS84"], "semiaxis": ["6378137.00"], "depthdn": ["Instantaneous sea level"], "depthres": ["0.01"], "depthdu": ["meters"], "depthem": ["Explicit depth coordinate included with horizontal coordinates"], "resdesc": ["KingmanPalmyra_line_411"]}}`.
- XYZ coordinate context: `{"evidence": {"westbc": ["-162.73557"], "eastbc": ["-162.58440"], "northbc": ["9.98421"], "southbc": ["9.90542"], "geogunit": ["Decimal degrees"], "horizdn": ["WGS84"], "latres": ["0.000005"], "longres": ["0.000005"], "depthdn": ["Instantaneous sea level"], "depthdu": ["meters"], "depthres": ["0.01"], "depthem": ["Explicit depth coordinate included with horizontal coordinates"]}, "interpretation": "The matching line-411 sidecar reports geographic units in decimal degrees (horizontal datum WGS84) and an explicit depth coordinate in meters referenced to instantaneous sea level. The sample's three numeric ranges are consistent with longitude, latitude, and depth in that order, but the text sample and sidecar fields do not independently state XYZ column order; treat that mapping as provisional."}`.
- The matching sidecar supports decimal-degree horizontal coordinates and depth in meters relative to instantaneous sea level. The likely XYZ column order is provisional; confirm its linkage to this exact delivered file and establish survey quality before georeferenced reconstruction.
- The TAR.GZ archive is enumerated and streamed in place; no archive files are extracted to the dataset tree.

## 7. Exact duplicates and possible leakage

- Exact duplicate groups: 2; excess copies: 7.
- dHash candidate pairs: 5,867,701 (64-bit dHash, Hamming distance <= 5).
- Cross-dataset and within-dataset candidate pairs are in `DATASET_DUPLICATES_REPORT.md`. Near duplicates may be adjacent video frames or repeated views and are not automatically leakage.
- DRISHTI is outside `datasets/`; it is included as an external comparator only when its files are present. Results are reported by dataset names/paths; no datasets are merged.
- Mission-, scene-, and timestamp-level split leakage cannot be ruled out from file hashes alone. Use survey/mission identifiers and source metadata when creating splits.

## 8. Provenance and licensing

License evidence is extracted only from local READMEs/license/citation documents. UNKNOWN means the local files do not establish dataset-specific terms; it is not permission to redistribute.

- **SubPipeMini:** UNKNOWN; local documents: `none found`.
- **SubPipeMini2:** UNKNOWN; local documents: `none found`.
- **SeaClear Marine Debris Dataset:** UNKNOWN; local documents: `datasets/Seaclear Marine Debris Dataset/README.txt`.
- **SeaClear2.0 (sc2_marseilles_udod):** UNKNOWN; local documents: `none found`.
- **AI4Shipwrecks:** UNKNOWN; local documents: `none found`.
- **NOAA RB1601 bathymetry sample:** UNKNOWN; local documents: `none found`.
- **NOAA RB1601 XML metadata:** UNKNOWN; local documents: `none found`.
- **NOAA RB1601 file-level metadata archive:** UNKNOWN; local documents: `none found`.
- **DRISHTI (external comparator):** CC-BY-SA-4.0 stated by project documentation; verify against current original dataset card; local documents: `README.md`.

Check original dataset source pages and publications before redistribution or commercial use. A software repository's code license does not automatically cover downloaded dataset contents.

## 9. Algorithm compatibility

| Algorithm | READY | PARTIALLY READY | NOT READY |
|---|---|---|---|
| YOLO object detection | DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini, SubPipeMini2 | — | AI4Shipwrecks |
| U-Net segmentation | — | AI4Shipwrecks, SubPipeMini | DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini2 |
| DeepLabV3+ segmentation | — | AI4Shipwrecks, SubPipeMini | DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini2 |
| Convolutional Autoencoder | — | AI4Shipwrecks, DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini, SubPipeMini2 | — |
| ResNet classification | — | DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini, SubPipeMini2 | AI4Shipwrecks |
| EfficientNet classification | — | DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini, SubPipeMini2 | AI4Shipwrecks |
| Isolation Forest | — | AI4Shipwrecks, DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini, SubPipeMini2 | — |
| Image enhancement / CLAHE | AI4Shipwrecks, DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini, SubPipeMini2 | — | — |
| Image mosaicking | — | AI4Shipwrecks, DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini, SubPipeMini2 | — |
| Camera-sonar fusion | — | SeaClear2.0 (sc2_marseilles_udod), SubPipeMini, SubPipeMini2 | AI4Shipwrecks, DRISHTI (external comparator), SeaClear Marine Debris Dataset |
| SLAM | — | SubPipeMini, SubPipeMini2 | AI4Shipwrecks, DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod) |
| Point-cloud processing | NOAA RB1601 bathymetry sample | — | — |
| Bathymetric reconstruction | — | NOAA RB1601 bathymetry sample | — |
| Seabed change detection | — | — | NOAA RB1601 bathymetry sample |
| Digital Twin visualization | — | AI4Shipwrecks, DRISHTI (external comparator), NOAA RB1601 bathymetry sample, SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini, SubPipeMini2 | — |
| Confidence calibration | — | DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini, SubPipeMini2 | AI4Shipwrecks |
| Human-in-the-loop review | AI4Shipwrecks, DRISHTI (external comparator), SeaClear Marine Debris Dataset, SeaClear2.0 (sc2_marseilles_udod), SubPipeMini, SubPipeMini2 | — | — |

The per-dataset details, missing requirements, and recommendations are in `ALGORITHM_COMPATIBILITY_MATRIX.csv`.

## 10. Data quality and recommended preprocessing

- Preserve all source data. Work on derived copies for image normalization, grayscale conversion, CLAHE, resizing, tiling, mask conversion, and coordinate transformation.
- Keep camera imagery, side-scan sonar imagery, segmentation masks, object boxes, sensor tables, and NOAA XYZ soundings in modality-specific pipelines. Do not train sonar segmentation from camera masks.
- Verify label/image pairs, class mappings, image dimensions, mask pixel values, and coordinate conventions before model training.
- For sequence data, split by mission, site, line, or source scene. Keep camera-sonar synchronized observations together. Preserve official test splits such as AI4Shipwrecks test.
- Investigate class imbalance using the measured class counts; avoid random frame-level splits for temporally adjacent images.

## 11. Recommended project architecture

Maintain a read-only source-data layer, a versioned derived-data/preprocessing layer, dataset-specific parsers and pairing manifests, then model-specific training/evaluation adapters. Keep annotation schema conversions explicit and reversible. Store split definitions by mission/scene. For NOAA, add a validated CRS/unit interpretation step before producing georeferenced surfaces. Keep camera-sonar fusion, segmentation, detection, and current MarineScanAI inference as separate model/data contracts.

## 12. Missing requirements and next steps

1. Obtain a local RAR-capable tool to enumerate and CRC-check the SeaClear archive; compare it fully with the extracted tree.
2. Verify dataset-specific licenses, citations, and redistribution terms from original publishers.
3. Confirm SeaClear2.0 class-ID names from source metadata; do not infer them from IDs alone.
4. Visually inspect candidate AI4Shipwrecks/SubPipe mask overlays and confirm modalities/semantics before segmentation training.
5. Confirm SubPipe timestamp relationships, calibration transforms, coordinate frames, units, and sensor quality before fusion, mosaicking, or SLAM.
6. Confirm the NOAA XYZ column order and that the matching line-411 sidecar applies to this exact file before geospatial visualization.
7. Review duplicate candidates with scene metadata and build group-aware splits; do not auto-delete or merge.

## 13. Audit execution, limitations, and errors

- Audit elapsed times by phase: `{"annotation_and_mask_audit": 50.76500000001397, "archive_inspection": 156.5, "compatibility_and_provenance": 14.922000000020489, "duplicate_analysis": 161.89000000001397, "filesystem_and_image_inventory": 392.2179999999935, "image_statistics": 1.952999999979511, "noaa_inspection": 0.8129999999655411, "report_generation_prep": 0.03200000000651926, "total_before_report_generation": 812.4379999999655}` seconds.
- Processing errors/warnings captured: 0. Full examples are in `DATASET_AUDIT.json` under `audit_errors`.
- Archive ZIP payloads are read fully to validate member CRCs. RAR contents are not inspectable with the tools available at audit time.
- Image statistics are one-image-at-a-time. No original dataset was extracted, renamed, moved, modified, merged, or deleted.
- Visual similarity is a hash-based candidate screen; it does not replace manual review or scene-level provenance.

### Algorithms with at least one READY dataset
- Human-in-the-loop review
- Image enhancement / CLAHE
- Point-cloud processing
- YOLO object detection

### Algorithms with at least one PARTIALLY READY dataset
- Bathymetric reconstruction
- Camera-sonar fusion
- Confidence calibration
- Convolutional Autoencoder
- DeepLabV3+ segmentation
- Digital Twin visualization
- EfficientNet classification
- Image mosaicking
- Isolation Forest
- ResNet classification
- SLAM
- U-Net segmentation

### Algorithms with NOT READY dataset entries
- Camera-sonar fusion
- Confidence calibration
- DeepLabV3+ segmentation
- EfficientNet classification
- ResNet classification
- SLAM
- Seabed change detection
- U-Net segmentation
- YOLO object detection

## Generated outputs

- `DATASET_AUDIT_REPORT.md` — this report.
- `DATASET_INVENTORY.csv` — one row per logical dataset/component.
- `DATASET_AUDIT.json` — structured audit findings.
- `DATASET_FILE_MANIFEST.csv` — physical files, hashes, and image metadata.
- `DATASET_DUPLICATES_REPORT.md` — exact and suspected visual duplicates.
- `ALGORITHM_COMPATIBILITY_MATRIX.csv` — algorithm-by-dataset readiness.
- `DATASET_STRUCTURE.txt` — directory-only tree plus top-level files.
- `AUDIT_README.md` — method, commands, checks, and limitations.
