"""Phase 1 dataset validation, taxonomy mapping, and leak-aware split manifests.

All functions in this module are read-only with respect to source datasets:
they inspect raw files and return structured derived manifests without moving,
renaming, or modifying original dataset data.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import DATASET_ROOT, ROOT_DIR

DATASETS_DIR = ROOT_DIR / "datasets"
AI4SHIPWRECKS_ROOT = DATASETS_DIR / "AI4Shipwrecks" / "AI4Shipwrecks"
SUBPIPE1_DATA_DIR = DATASETS_DIR / "SubPipeMini" / "SubPipeMini" / "DATA"
SUBPIPE2_DATA_DIR = DATASETS_DIR / "SubPipeMini2" / "SubPipeMiniSSS" / "DATA"
SEACLEAR_DIR = DATASETS_DIR / "Seaclear Marine Debris Dataset"
SEACLEAR2_DIR = DATASETS_DIR / "sc2_marseilles_udod" / "sc2_marseilles_udod"

# Documented coarse taxonomy for SeaClear Marine Debris categories while preserving
# every original category ID and name.
SEACLEAR_SUPERGROUPS: dict[str, str] = {
    "plant": "plant",
    "animal_etc": "animal",
    "animal_sponge": "animal",
    "animal_shells": "animal",
    "animal_urchin": "animal",
    "animal_fish": "animal",
    "animal_starfish": "animal",
    "rov_cable": "rov",
    "rov_tortuga": "rov",
    "rov_vehicle_leg": "rov",
    "rov_bluerov": "rov",
    "unknown_instance": "unknown",
}

# Location-disjoint split assignment for SeaClear Marine Debris.
SEACLEAR_SITE_SPLITS: dict[str, str] = {
    "Bistrina": "train",
    "Slano": "train",
    "Lokrum": "val",
    "Jakljan": "val",
    "Marseille": "test",
}


def seaclear_supergroup(category_name: str) -> str:
    """Return the documented coarse SeaClear group (`debris`, `animal`, `plant`, `rov`, `unknown`)."""
    return SEACLEAR_SUPERGROUPS.get(category_name, "debris")


def clamp_yolo_box(
    cx: float,
    cy: float,
    width: float,
    height: float,
    *,
    edge_tolerance: float = 1e-4,
) -> tuple[tuple[float, float, float, float] | None, str]:
    """Validate and optionally clamp a normalized YOLO bounding box.

    Returns ``(box, status)`` where *status* is one of ``"valid"``,
    ``"clamped_edge"``, or ``"invalid"``.
    """
    values = (cx, cy, width, height)
    if not all(math.isfinite(value) for value in values):
        return None, "invalid"
    if width <= 0.0 or height <= 0.0:
        return None, "invalid"
    if any(value < -edge_tolerance or value > 1.0 + edge_tolerance for value in values):
        return None, "invalid"

    x1 = cx - width / 2.0
    y1 = cy - height / 2.0
    x2 = cx + width / 2.0
    y2 = cy + height / 2.0
    if (
        x1 < -edge_tolerance
        or y1 < -edge_tolerance
        or x2 > 1.0 + edge_tolerance
        or y2 > 1.0 + edge_tolerance
    ):
        return None, "invalid"

    if x1 >= 0.0 and y1 >= 0.0 and x2 <= 1.0 and y2 <= 1.0:
        return (cx, cy, width, height), "valid"

    cx1 = max(0.0, min(1.0, x1))
    cy1 = max(0.0, min(1.0, y1))
    cx2 = max(0.0, min(1.0, x2))
    cy2 = max(0.0, min(1.0, y2))
    nw = cx2 - cx1
    nh = cy2 - cy1
    if nw <= 0.0 or nh <= 0.0:
        return None, "invalid"
    return ((cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0, nw, nh), "clamped_edge"


def inspect_subpipe_segmentation(subpipe1_data_dir: Path = SUBPIPE1_DATA_DIR) -> dict[str, Any]:
    """Verify the true modality and mask semantics of ``SubPipeMini/DATA/Segmentation``."""
    seg_dir = subpipe1_data_dir / "Segmentation"
    cam0_stems = {
        path.stem
        for path in (subpipe1_data_dir / "Cam0_images").glob("*.jpg")
        if path.is_file()
    }
    sss_hf_stems = {
        path.stem
        for path in (subpipe1_data_dir / "SSS_HF_images" / "Image").glob("*")
        if path.is_file()
    }
    sss_lf_stems = {
        path.stem
        for path in (subpipe1_data_dir / "SSS_LF_images" / "Image").glob("*")
        if path.is_file()
    }

    label_files = sorted(seg_dir.glob("*_label.png")) if seg_dir.is_dir() else []
    source_files = sorted(
        path for path in seg_dir.glob("*.jpg") if path.is_file()
    ) if seg_dir.is_dir() else []

    matched_cam0 = 0
    matched_sss_hf = 0
    matched_sss_lf = 0
    mask_sizes: Counter[str] = Counter()
    pixel_values: set[int] = set()
    for mask_path in label_files:
        stem = mask_path.stem.removesuffix("_label")
        if stem in cam0_stems:
            matched_cam0 += 1
        if stem in sss_hf_stems:
            matched_sss_hf += 1
        if stem in sss_lf_stems:
            matched_sss_lf += 1
        with Image.open(mask_path) as image:
            mask_sizes[f"{image.width}x{image.height}"] += 1
            colors = image.convert("L").getcolors(maxcolors=512)
            if colors is not None:
                pixel_values.update(int(value) for _, value in colors)

    return {
        "segmentation_dir": str(seg_dir),
        "total_mask_files": len(label_files),
        "total_copied_source_images": len(source_files),
        "matched_to_cam0_images": matched_cam0,
        "matched_to_sss_hf_images": matched_sss_hf,
        "matched_to_sss_lf_images": matched_sss_lf,
        "mask_dimensions": dict(mask_sizes),
        "distinct_mask_pixel_values": sorted(pixel_values),
        "verified_modality": "camera_cam0_gopro" if matched_cam0 > 0 and matched_sss_hf == 0 else "unverified",
        "suitable_for_sonar_unet": False if matched_sss_hf == 0 else None,
        "finding": (
            "SubPipeMini/DATA/Segmentation contains 2704x1520 RGB GoPro (Cam0) frames and "
            "indexed _label.png masks (values 0 and 38), with zero matches to SSS_HF/SSS_LF. "
            "Must NOT be used for sonar U-Net training."
        ),
    }


def _drishti_timestamps(drishti_root: Path = DATASET_ROOT) -> set[str]:
    """Extract SubPipe-style unix timestamp tokens embedded in DRISHTI image filenames."""
    stems: set[str] = set()
    if not drishti_root.is_dir():
        return stems
    for split in ("train", "val", "test"):
        image_dir = drishti_root / split / "images"
        if not image_dir.is_dir():
            continue
        for path in image_dir.iterdir():
            if not path.is_file():
                continue
            parts = path.stem.split("_")
            # Examples: pipe_1693569376.780_x1500, bg_1693569221.750_x1000
            if len(parts) >= 2 and parts[1].replace(".", "", 1).isdigit():
                stems.add(parts[1])
    return stems


def _subpipe_sensor_index(data_dir: Path) -> dict[str, dict[str, str]]:
    """Index ``EstimatedState.csv`` by rounded timestamp and filename stem."""
    state_csv = data_dir / "EstimatedState.csv"
    if not state_csv.is_file():
        return {}
    by_stem: dict[str, dict[str, str]] = {}
    with state_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image_ref = (row.get("image") or "").strip()
            if not image_ref:
                continue
            stem = Path(image_ref).stem
            by_stem[stem] = {
                "timestamp": (row.get("timestamp") or "").strip(),
                "x_m": (row.get(" x (m)") or row.get("x (m)") or "").strip(),
                "y_m": (row.get(" y (m)") or row.get("y (m)") or "").strip(),
                "z_m": (row.get(" z (m)") or row.get("z (m)") or "").strip(),
                "depth_m": (row.get(" depth (m)") or row.get("depth (m)") or "").strip(),
                "alt_m": (row.get(" alt (m)") or row.get("alt (m)") or "").strip(),
            }
    return by_stem


def _scan_subpipe_sonar_stream(
    stream_dir: Path,
    *,
    dataset_label: str,
    frequency_label: str,
    drishti_ts: set[str],
    sensor_stems: set[str],
) -> dict[str, Any]:
    image_dir = stream_dir / "Image"
    yolo_dir = stream_dir / "YOLO_Annotation"
    coco_path = stream_dir / "COCO_Annotation" / "coco_format.json"

    images = sorted(path for path in image_dir.iterdir() if path.is_file()) if image_dir.is_dir() else []
    typo_bpm_files = [path.name for path in images if path.suffix.lower() == ".bpm"]
    coco_data = json.loads(coco_path.read_text(encoding="utf-8")) if coco_path.is_file() else {}
    coco_images = {img["id"]: img for img in coco_data.get("images", [])}
    coco_epsilon_boxes = 0
    coco_hard_invalid_boxes = 0
    for ann in coco_data.get("annotations", []):
        img = coco_images.get(ann.get("image_id"))
        bbox = ann.get("bbox")
        if not img or not isinstance(bbox, list) or len(bbox) < 4:
            coco_hard_invalid_boxes += 1
            continue
        x, y, w, h = (float(v) for v in bbox[:4])
        iw = float(img["width"])
        ih = float(img["height"])
        if w <= 0 or h <= 0 or x < -1e-6 or y < -1e-6 or x + w > iw + 1e-6 or y + h > ih + 1e-6:
            coco_hard_invalid_boxes += 1
        elif x < 0 or y < 0 or x + w > iw or y + h > ih:
            coco_epsilon_boxes += 1

    drishti_overlaps = [path.stem for path in images if path.stem in drishti_ts]
    yolo_label_files = [
        path for path in yolo_dir.glob("*.txt") if path.is_file() and path.name != "classes.txt"
    ] if yolo_dir.is_dir() else []

    return {
        "dataset": dataset_label,
        "frequency": frequency_label,
        "image_count": len(images),
        "typo_bpm_count": len(typo_bpm_files),
        "yolo_label_files": len(yolo_label_files),
        "coco_annotations": len(coco_data.get("annotations", [])),
        "coco_categories": coco_data.get("categories", []),
        "coco_epsilon_clamped_boxes": coco_epsilon_boxes,
        "coco_hard_invalid_boxes": coco_hard_invalid_boxes,
        "drishti_timestamp_overlap_count": len(drishti_overlaps),
        "drishti_timestamp_overlap_examples": drishti_overlaps[:10],
        "sensor_csv_row_count": len(sensor_stems),
    }


def build_subpipe_manifest(
    subpipe1_dir: Path = SUBPIPE1_DATA_DIR,
    subpipe2_dir: Path = SUBPIPE2_DATA_DIR,
    drishti_root: Path = DATASET_ROOT,
) -> dict[str, Any]:
    """Build Phase 1 manifest for SubPipeMini & SubPipeMini2 and check DRISHTI overlap."""
    drishti_ts = _drishti_timestamps(drishti_root)
    sp1_sensors = _subpipe_sensor_index(subpipe1_dir)
    sp2_sensors = _subpipe_sensor_index(subpipe2_dir)

    streams = [
        _scan_subpipe_sonar_stream(
            subpipe1_dir / "SSS_HF_images",
            dataset_label="SubPipeMini",
            frequency_label="900kHz_HF",
            drishti_ts=drishti_ts,
            sensor_stems=set(sp1_sensors),
        ),
        _scan_subpipe_sonar_stream(
            subpipe1_dir / "SSS_LF_images",
            dataset_label="SubPipeMini",
            frequency_label="455kHz_LF",
            drishti_ts=drishti_ts,
            sensor_stems=set(sp1_sensors),
        ),
        _scan_subpipe_sonar_stream(
            subpipe2_dir / "SSS_HF_images",
            dataset_label="SubPipeMini2",
            frequency_label="900kHz_HF",
            drishti_ts=drishti_ts,
            sensor_stems=set(sp2_sensors),
        ),
        _scan_subpipe_sonar_stream(
            subpipe2_dir / "SSS_LF_images",
            dataset_label="SubPipeMini2",
            frequency_label="455kHz_LF",
            drishti_ts=drishti_ts,
            sensor_stems=set(sp2_sensors),
        ),
    ]

    return {
        "schema_version": 1,
        "drishti_embedded_timestamps": len(drishti_ts),
        "subpipe_segmentation_audit": inspect_subpipe_segmentation(subpipe1_dir),
        "sonar_streams": streams,
        "leakage_guidance": (
            "DRISHTI pipeline/background tiles share exact unix-second timestamps (1693569xxx) "
            "with SubPipeMini2. Keep SubPipeMini (1693573xxx) and SubPipeMini2 separated when "
            "evaluating DRISHTI-trained sonar models so overlapping scenes do not leak into test."
        ),
    }


def build_seaclear_split_manifest(
    seaclear_root: Path = SEACLEAR_DIR,
    site_splits: dict[str, str] = SEACLEAR_SITE_SPLITS,
) -> dict[str, Any]:
    """Resolve SeaClear COCO images to site folders and build location-disjoint splits."""
    coco_path = seaclear_root / "dataset.json"
    if not coco_path.is_file():
        raise FileNotFoundError(f"SeaClear COCO file not found: {coco_path}")
    data = json.loads(coco_path.read_text(encoding="utf-8"))

    disk_by_name: dict[str, list[str]] = {}
    for jpg in seaclear_root.rglob("*.jpg"):
        rel = jpg.relative_to(seaclear_root).as_posix()
        disk_by_name.setdefault(jpg.name, []).append(rel)

    categories = {int(c["id"]): c["name"] for c in data.get("categories", [])}
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in data.get("annotations", []):
        annotations_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    split_images: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_ann_counts: Counter[str] = Counter()
    supergroup_counts: dict[str, Counter[str]] = {
        split: Counter() for split in ("train", "val", "test")
    }
    site_camera_counts: Counter[str] = Counter()
    missing: list[str] = []
    ambiguous: list[str] = []

    for img in data.get("images", []):
        name = Path(str(img["file_name"])).name
        matches = disk_by_name.get(name, [])
        if not matches:
            missing.append(name)
            continue
        if len(matches) > 1:
            ambiguous.append(name)
            continue
        rel_path = matches[0]
        parts = rel_path.split("/")
        site = parts[0]
        camera = parts[1] if len(parts) > 2 else "unknown"
        split = site_splits.get(site, "train")
        site_camera_counts[f"{site}/{camera}->{split}"] += 1

        anns = annotations_by_image.get(int(img["id"]), [])
        split_ann_counts[split] += len(anns)
        for ann in anns:
            cat_name = categories.get(int(ann["category_id"]), "unknown_instance")
            supergroup_counts[split][seaclear_supergroup(cat_name)] += 1

        split_images[split].append(
            {
                "image_id": int(img["id"]),
                "file_name": name,
                "relative_path": rel_path,
                "site": site,
                "camera": camera,
                "width": int(img["width"]),
                "height": int(img["height"]),
                "annotation_count": len(anns),
            }
        )

    return {
        "schema_version": 1,
        "dataset": "SeaClear Marine Debris Dataset",
        "modality": "underwater_camera",
        "total_images": len(data.get("images", [])),
        "total_annotations": len(data.get("annotations", [])),
        "missing_images": len(missing),
        "ambiguous_images": len(ambiguous),
        "site_splits": site_splits,
        "split_image_counts": {k: len(v) for k, v in split_images.items()},
        "split_annotation_counts": dict(split_ann_counts),
        "split_supergroup_counts": {k: dict(v) for k, v in supergroup_counts.items()},
        "site_camera_distribution": dict(sorted(site_camera_counts.items())),
        "categories": [
            {
                "id": int(c["id"]),
                "name": c["name"],
                "supergroup": seaclear_supergroup(c["name"]),
            }
            for c in data.get("categories", [])
        ],
        "splits": split_images,
    }


def build_seaclear2_manifest(seaclear2_root: Path = SEACLEAR2_DIR) -> dict[str, Any]:
    """Validate SeaClear2.0 paired camera-sonar frames and clean normalized YOLO boxes."""
    cam_img_dir = seaclear2_root / "camera_images"
    son_img_dir = seaclear2_root / "sonar_images"
    cam_lbl_dir = seaclear2_root / "camera_labels"
    son_lbl_dir = seaclear2_root / "sonar_labels"

    cam_imgs = {p.stem: p for p in sorted(cam_img_dir.iterdir()) if p.is_file()}
    son_imgs = {p.stem: p for p in sorted(son_img_dir.iterdir()) if p.is_file()}

    def audit_labels(lbl_dir: Path) -> dict[str, Any]:
        stats: Counter[str] = Counter()
        classes: Counter[str] = Counter()
        dropped_examples: list[dict[str, Any]] = []
        file_count = 0
        for lbl_path in sorted(lbl_dir.glob("*.txt")):
            file_count += 1
            for line_num, raw in enumerate(lbl_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                parts = raw.split()
                if not parts:
                    continue
                cls_id = parts[0]
                if len(parts) != 5:
                    stats["malformed"] += 1
                    continue
                cx, cy, w, h = (float(v) for v in parts[1:])
                cleaned, status = clamp_yolo_box(cx, cy, w, h)
                stats[status] += 1
                if cleaned is not None:
                    classes[cls_id] += 1
                elif len(dropped_examples) < 10:
                    dropped_examples.append(
                        {"file": lbl_path.name, "line": line_num, "class_id": cls_id, "raw": raw}
                    )
        return {
            "label_files": file_count,
            "box_status_counts": dict(stats),
            "valid_class_counts": dict(sorted(classes.items())),
            "dropped_examples": dropped_examples,
        }

    paired_stems = sorted(set(cam_imgs) & set(son_imgs))
    return {
        "schema_version": 1,
        "dataset": "SeaClear2.0 (sc2_marseilles_udod)",
        "camera_image_count": len(cam_imgs),
        "sonar_image_count": len(son_imgs),
        "paired_camera_sonar_count": len(paired_stems),
        "camera_only_count": len(set(cam_imgs) - set(son_imgs)),
        "sonar_only_count": len(set(son_imgs) - set(cam_imgs)),
        "camera_label_audit": audit_labels(cam_lbl_dir),
        "sonar_label_audit": audit_labels(son_lbl_dir),
        "class_mapping_status": (
            "Numeric IDs 0..3 present without a local classes.yaml/names file; "
            "notice sonar_labels uses only ID '0' (1,048 valid boxes after dropping 1 zero-width box) "
            "while camera_labels uses IDs '1', '2', '3'. Confirm upstream mapping before merging labels."
        ),
        "paired_stems_sample": paired_stems[:20],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_drishti_manifest(drishti_root: Path = DATASET_ROOT) -> dict[str, Any]:
    """Build a read-only DRISHTI split, label, hash, and overlap manifest."""
    class_names = {0: "crab_pot", 1: "submarine_pipeline", 2: "shipwreck", 3: "ghost_net", 4: "mine_cylinder"}
    splits: dict[str, dict[str, Any]] = {}
    stems_by_split: dict[str, set[str]] = {}
    hashes_by_split: dict[str, dict[str, list[str]]] = {}

    for split in ("train", "val", "test"):
        image_dir = drishti_root / split / "images"
        label_dir = drishti_root / split / "labels"
        images = sorted(path for path in image_dir.iterdir() if path.is_file()) if image_dir.is_dir() else []
        labels = sorted(path for path in label_dir.iterdir() if path.is_file()) if label_dir.is_dir() else []

        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        stems_by_split[split] = image_stems
        hashes: dict[str, list[str]] = {}
        class_counts: Counter[str] = Counter()
        malformed_label_lines: list[dict[str, Any]] = []
        invalid_boxes = 0
        out_of_bounds = 0
        instance_count = 0

        for image_path in images:
            try:
                digest = _sha256_file(image_path)
                hashes.setdefault(digest, []).append(image_path.name)
            except OSError:
                continue

        for label_path in labels:
            try:
                lines = label_path.read_text(encoding="utf-8-sig").splitlines()
            except OSError:
                continue
            for line_number, raw in enumerate(lines, 1):
                fields = raw.split()
                if not fields:
                    continue
                if len(fields) != 5:
                    malformed_label_lines.append(
                        {"label": label_path.name, "line": line_number, "reason": "not five YOLO fields"}
                    )
                    continue
                try:
                    class_id = int(fields[0])
                    cx, cy, width, height = (float(value) for value in fields[1:])
                except (TypeError, ValueError):
                    malformed_label_lines.append(
                        {"label": label_path.name, "line": line_number, "reason": "non-numeric fields"}
                    )
                    continue
                instance_count += 1
                class_counts[class_names.get(class_id, f"class_{class_id}")] += 1
                values = (cx, cy, width, height)
                if not all(math.isfinite(value) for value in values):
                    invalid_boxes += 1
                    continue
                if width <= 0 or height <= 0:
                    invalid_boxes += 1
                    continue
                if any(value < -1e-6 or value > 1.0 + 1e-6 for value in values):
                    out_of_bounds += 1
                x1 = cx - width / 2
                y1 = cy - height / 2
                x2 = cx + width / 2
                y2 = cy + height / 2
                if x1 < -1e-6 or y1 < -1e-6 or x2 > 1.0 + 1e-6 or y2 > 1.0 + 1e-6:
                    out_of_bounds += 1

        hashes_by_split[split] = hashes
        splits[split] = {
            "image_count": len(images),
            "label_count": len(labels),
            "images_without_labels": sorted(image_stems - label_stems),
            "labels_without_images": sorted(label_stems - image_stems),
            "class_instance_counts": dict(sorted(class_counts.items())),
            "instance_count": instance_count,
            "malformed_label_line_count": len(malformed_label_lines),
            "malformed_label_examples": malformed_label_lines[:20],
            "invalid_or_nonpositive_box_count": invalid_boxes,
            "out_of_bounds_box_count": out_of_bounds,
        }

    stem_overlaps = {
        "train_val": sorted(stems_by_split["train"] & stems_by_split["val"]),
        "train_test": sorted(stems_by_split["train"] & stems_by_split["test"]),
        "val_test": sorted(stems_by_split["val"] & stems_by_split["test"]),
        "all_three": sorted(
            stems_by_split["train"] & stems_by_split["val"] & stems_by_split["test"]
        ),
    }

    hash_locations: dict[str, set[str]] = {}
    hash_names: dict[str, set[str]] = {}
    for split, hashes in hashes_by_split.items():
        for digest, names in hashes.items():
            hash_locations.setdefault(digest, set()).add(split)
            hash_names.setdefault(digest, set()).update(names)
    exact_hash_cross_split = [
        {
            "sha256": digest,
            "splits": sorted(hash_locations[digest]),
            "filenames": sorted(hash_names[digest]),
        }
        for digest, locations in hash_locations.items()
        if len(locations) > 1
    ]

    return {
        "schema_version": 1,
        "dataset": "DRISHTI",
        "modality": "side-scan_sonar",
        "annotation_format": "YOLO",
        "classes": class_names,
        "splits": splits,
        "stem_overlaps": {
            key: {
                "count": len(value),
                "examples": value[:100],
            }
            for key, value in stem_overlaps.items()
        },
        "exact_hash_cross_split": exact_hash_cross_split,
        "leakage_status": (
            "NEEDS_INVESTIGATION"
            if stem_overlaps["all_three"] or stem_overlaps["train_val"] or stem_overlaps["train_test"] or stem_overlaps["val_test"] or exact_hash_cross_split
            else "NO_EXACT_OR_STEM_OVERLAP_FOUND"
        ),
    }


def write_phase1_manifests(output_dir: Path | None = None) -> dict[str, Path]:
    """Generate and persist all Phase 1 derived validation manifests without modifying raw data."""
    target_dir = output_dir or (ROOT_DIR / "dataset_audit_reports" / "manifests")
    target_dir.mkdir(parents=True, exist_ok=True)

    subpipe = build_subpipe_manifest()
    seaclear = build_seaclear_split_manifest()
    seaclear2 = build_seaclear2_manifest()
    drishti = build_drishti_manifest()
    from src.segmentation import validate_ai4shipwrecks_dataset
    ai4shipwrecks = validate_ai4shipwrecks_dataset(AI4SHIPWRECKS_ROOT)

    # Compact summary excludes the full 8,610-row list which lives in seaclear_location_splits.json
    seaclear_summary = {k: v for k, v in seaclear.items() if k != "splits"}
    summary = {
        "schema_version": 1,
        "drishti": drishti,
        "ai4shipwrecks": ai4shipwrecks,
        "subpipe": subpipe,
        "seaclear_summary": seaclear_summary,
        "seaclear2": seaclear2,
    }

    paths = {
        "summary": target_dir / "phase1_validation_summary.json",
        "subpipe": target_dir / "subpipe_manifest.json",
        "seaclear_splits": target_dir / "seaclear_location_splits.json",
        "seaclear2_paired": target_dir / "seaclear2_paired_manifest.json",
        "drishti": target_dir / "drishti_validation_manifest.json",
        "ai4shipwrecks": target_dir / "ai4shipwrecks_validation_manifest.json",
    }
    paths["summary"].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    paths["subpipe"].write_text(json.dumps(subpipe, indent=2) + "\n", encoding="utf-8")
    paths["seaclear_splits"].write_text(json.dumps(seaclear, indent=2) + "\n", encoding="utf-8")
    paths["seaclear2_paired"].write_text(json.dumps(seaclear2, indent=2) + "\n", encoding="utf-8")
    paths["drishti"].write_text(json.dumps(drishti, indent=2) + "\n", encoding="utf-8")
    paths["ai4shipwrecks"].write_text(json.dumps(ai4shipwrecks, indent=2) + "\n", encoding="utf-8")
    return paths
