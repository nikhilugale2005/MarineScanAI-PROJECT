from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import os
import re
import sqlite3
import statistics
import tarfile
import time
import zipfile
import xml.etree.ElementTree as ET
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

try:
    from PIL import Image, UnidentifiedImageError
except ImportError as exc:
    raise SystemExit(
        "Pillow is required to inspect image dimensions and signatures. "
        "Install the dependency in the project virtual environment, then rerun."
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASETS_ROOT = PROJECT_ROOT / "datasets"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "dataset_audit_reports"
DRISHTI_ROOT = PROJECT_ROOT / "drishti_dataset"
CHUNK_SIZE = 1024 * 1024
IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".pbm",
    ".pgm",
    ".ppm",
    ".pnm",
}
ARCHIVE_SUFFIXES = {".zip", ".rar", ".7z", ".tar", ".gz", ".tgz"}
TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".jsonl",
    ".md",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}

DATASET_NAMES = {
    "ai4shipwrecks": "AI4Shipwrecks",
    "sc2_marseilles_udod": "SeaClear2.0 (sc2_marseilles_udod)",
    "seaclear marine debris dataset": "SeaClear Marine Debris Dataset",
    "subpipemini": "SubPipeMini",
    "subpipemini2": "SubPipeMini2",
}
ARCHIVE_DATASETS = {
    "ai4shipwrecks.zip": "AI4Shipwrecks",
    "sc2_marseilles_udod.zip": "SeaClear2.0 (sc2_marseilles_udod)",
    "seaclear marine debris dataset.rar": "SeaClear Marine Debris Dataset",
    "subpipemini.zip": "SubPipeMini",
    "subpipemini2.zip": "SubPipeMini2",
    "v1_file_metadata.tar.gz": "NOAA RB1601 file-level metadata archive",
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    raise TypeError(type(value).__name__)


def _normal_relative(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return os.path.relpath(path.resolve(), base.resolve()).replace("\\", "/")


def _walk_files(root: Path) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    skipped_links: list[str] = []
    if not root.is_dir():
        return files, skipped_links
    for current, dirs, names in os.walk(root, followlinks=False):
        current_path = Path(current)
        safe_dirs = []
        for name in sorted(dirs):
            child = current_path / name
            try:
                if child.is_symlink():
                    skipped_links.append(str(child))
                else:
                    safe_dirs.append(name)
            except OSError as exc:
                logging.warning("Could not inspect directory %s: %s", child, exc)
        dirs[:] = safe_dirs
        for name in sorted(names):
            path = current_path / name
            try:
                if path.is_file() and not path.is_symlink():
                    files.append(path)
                elif path.is_symlink():
                    skipped_links.append(str(path))
            except OSError as exc:
                logging.warning("Could not inspect file %s: %s", path, exc)
    return files, skipped_links


def _dataset_for_path(path: Path, datasets_root: Path) -> str:
    try:
        relative = path.resolve().relative_to(datasets_root.resolve())
    except ValueError:
        if DRISHTI_ROOT in path.resolve().parents:
            return "DRISHTI (external comparator)"
        return "External comparator"
    if not relative.parts:
        return "Unclassified"
    first = relative.parts[0]
    archive_name = ARCHIVE_DATASETS.get(first.casefold())
    if archive_name:
        return archive_name
    mapped = DATASET_NAMES.get(first.casefold())
    if mapped:
        return mapped
    if first.casefold() == "kingmanpalmyra_line_411.xyz.mb162":
        return "NOAA RB1601 bathymetry sample"
    if first.casefold() == "rb1601_multibeam.xml":
        return "NOAA RB1601 XML metadata"
    if first.casefold() == "v1_file_metadata.tar.gz":
        return "NOAA RB1601 file-level metadata archive"
    return "Unclassified"


def _file_type(path: Path, dataset_name: str, image_info: dict | None = None) -> str:
    suffix = path.suffix.casefold()
    name = path.name.casefold()
    parts = {part.casefold() for part in path.parts}
    if name.endswith((".tar.gz", ".tgz")) or suffix in {".zip", ".rar", ".7z", ".tar"}:
        return "archive"
    if image_info and image_info.get("read_status") in {
        "ok",
        "metadata_only_large",
        "unreadable",
    }:
        return "image"
    if any(
        _is_label_path_part(part)
        or part in {"masks", "mask", "segmentation", "segmentations"}
        for part in parts
    ):
        return "annotation"
    if suffix in {".yaml", ".yml"} and any(token in name for token in ("data", "dataset", "config")):
        return "metadata"
    if suffix in {".json", ".jsonl", ".xml", ".csv"} and any(
        token in name for token in ("annotation", "label", "dataset", "metadata", "manifest", "class")
    ):
        return "annotation" if any(token in name for token in ("annotation", "label")) else "metadata"
    if name.startswith(("readme", "license", "licence", "citation", "notice")):
        return "documentation"
    if suffix in {".md", ".rst"}:
        return "documentation"
    if suffix in {".csv", ".xml", ".json", ".jsonl", ".yaml", ".yml"}:
        return "metadata"
    if suffix in {".pt", ".pth", ".onnx", ".engine", ".ckpt", ".weights"}:
        return "model"
    if dataset_name.startswith("NOAA") and path.name.casefold().endswith(".mb162"):
        return "bathymetry"
    return "other"


def _is_image_signature(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            head = handle.read(16)
    except OSError:
        return False
    return (
        head.startswith(b"\xff\xd8\xff")
        or head.startswith(b"\x89PNG\r\n\x1a\n")
        or head.startswith((b"BM", b"II*\x00", b"MM\x00*"))
        or (head.startswith(b"RIFF") and head[8:12] == b"WEBP")
        or head.startswith((b"II+\x00", b"MM\x00+"))
        or head[:2] in {b"P1", b"P2", b"P3", b"P4", b"P5", b"P6"}
    )


def _dhash(image: Image.Image) -> str:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.get_flattened_data())
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | int(
                pixels[row * 9 + col] > pixels[row * 9 + col + 1]
            )
    return f"{value:016x}"


def _bit_depth(mode: str) -> int | None:
    if mode == "1":
        return 1
    if mode.startswith("I;16"):
        return 16
    if mode == "I":
        return 32
    if mode == "F":
        return 32
    if mode in {"L", "P", "RGB", "RGBA", "CMYK", "YCbCr", "LAB", "HSV"}:
        return 8
    return None


def _mask_values(image: Image.Image) -> dict[str, Any]:
    gray = image.convert("L")
    colors = gray.getcolors(maxcolors=65536)
    if colors is None:
        return {"unique_values": None, "values": [], "empty": None}
    values = sorted(value for _, value in colors)
    total = sum(count for count, _ in colors)
    nonzero = total - sum(count for count, value in colors if value == 0)
    return {
        "unique_values": len(values),
        "values": values[:257],
        "empty": nonzero == 0 or len(values) <= 1,
    }


def _inspect_image(path: Path, mask_candidate: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "read_status": "unreadable",
        "image_format": None,
        "image_width": None,
        "image_height": None,
        "image_mode": None,
        "image_channels": None,
        "bit_depth": None,
        "aspect_ratio": None,
        "dhash": None,
        "mask_values": None,
        "error": None,
    }
    try:
        with Image.open(path) as image:
            detected_format = image.format
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode
            bands = len(image.getbands())
            channel_label = (
                "grayscale"
                if bands == 1
                else "RGB"
                if bands == 3
                else "RGBA/4-channel"
                if bands == 4
                else f"other-{bands}-channel"
            )
            result.update(
                read_status="metadata_only_large"
                if width * height > 100_000_000
                else "ok",
                image_format=detected_format,
                image_width=width,
                image_height=height,
                image_mode=mode,
                image_channels=channel_label,
                bit_depth=_bit_depth(mode),
                aspect_ratio=width / height if height else None,
            )
            if width * height > 100_000_000:
                result["error"] = (
                    "Pixel decode and perceptual hash skipped above the 100-million-pixel safety limit."
                )
                return result
            image.load()
            result["dhash"] = _dhash(image)
            if mask_candidate:
                result["mask_values"] = _mask_values(image)
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _hash_file(path: Path) -> tuple[str | None, int | None, str | None]:
    sha = hashlib.sha256()
    crc = 0
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(CHUNK_SIZE)
                if not chunk:
                    break
                sha.update(chunk)
                crc = zlib.crc32(chunk, crc)
        return sha.hexdigest(), crc & 0xFFFFFFFF, None
    except OSError as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


class AuditCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS file_cache (
                path TEXT PRIMARY KEY,
                size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                metadata_json TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def get(self, path: Path, size: int, mtime_ns: int) -> dict | None:
        row = self.conn.execute(
            "SELECT metadata_json FROM file_cache WHERE path=? AND size=? AND mtime_ns=?",
            (str(path.resolve()), size, mtime_ns),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, path: Path, size: int, mtime_ns: int, metadata: dict) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO file_cache(path,size,mtime_ns,metadata_json) VALUES(?,?,?,?)",
            (str(path.resolve()), size, mtime_ns, json.dumps(metadata)),
        )

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()


def _candidate_mask(path: Path) -> bool:
    parts = [part.casefold() for part in path.parts]
    stem = path.stem.casefold()
    return (
        any(part in {"mask", "masks", "segmentation", "segmentations"} for part in parts)
        or "mask" in stem
        or "segmentation" in stem
        or "groundtruth" in stem
        or "ground_truth" in stem
        or ("labels" in parts and path.suffix.casefold() in IMAGE_SUFFIXES)
    )


def _is_label_path_part(part: str) -> bool:
    lowered = part.casefold()
    return (
        lowered in {"label", "labels", "annotation", "annotations"}
        or re.search(r"(?:^|[_-])labels?$", lowered) is not None
        or re.search(r"(?:^|[_-])annotations?$", lowered) is not None
    )


def _audit_physical_files(
    files: list[Path],
    datasets_root: Path,
    project_root: Path,
    output_root: Path,
    cache: AuditCache,
) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for index, path in enumerate(files, start=1):
        try:
            stat = path.stat()
            size = stat.st_size
            mtime_ns = stat.st_mtime_ns
            cached = cache.get(path, size, mtime_ns)
            is_image = (
                _is_image_signature(path)
                or path.suffix.casefold() in IMAGE_SUFFIXES
            )
            if cached is None or (is_image and "read_status" not in cached):
                sha, crc, hash_error = _hash_file(path)
                image_info = (
                    _inspect_image(path, _candidate_mask(path)) if is_image else {}
                )
                cached = {
                    "sha256": sha,
                    "crc32": crc,
                    "hash_error": hash_error,
                    **image_info,
                }
                cache.put(path, size, mtime_ns, cached)
            dataset_name = _dataset_for_path(path, datasets_root)
            record = {
                "absolute_path": str(path.resolve()),
                "relative_path": _normal_relative(path, project_root),
                "dataset_name": dataset_name,
                "file_extension": path.name.casefold()[-7:]
                if path.name.casefold().endswith(".tar.gz")
                else path.suffix.casefold(),
                "file_size_bytes": size,
                "mtime_ns": mtime_ns,
                **cached,
            }
            record["file_type"] = _file_type(path, dataset_name, record)
            if record.get("hash_error"):
                errors.append(f"{record['relative_path']}: {record['hash_error']}")
            if record.get("read_status") == "unreadable":
                errors.append(
                    f"{record['relative_path']}: {record.get('error') or 'image signature could not be decoded'}"
                )
            records.append(record)
            if index % 250 == 0 or index == len(files):
                cache.commit()
                logging.info("Audited %d/%d files", index, len(files))
        except OSError as exc:
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
            logging.warning("Could not audit %s: %s", path, exc)
    cache.commit()
    return records, errors


def _load_class_maps(records: list[dict], datasets_root: Path) -> dict[str, dict[str, str]]:
    class_maps: dict[str, dict[str, str]] = {}
    yaml_paths = [
        Path(row["absolute_path"])
        for row in records
        if Path(row["absolute_path"]).suffix.casefold() in {".yaml", ".yml"}
    ]
    external_config = PROJECT_ROOT / "drishti.yaml"
    if external_config.is_file():
        yaml_paths.append(external_config)
    try:
        import yaml
    except ImportError:
        logging.warning("PyYAML is unavailable; YAML class maps will not be parsed.")
        return class_maps
    for path in yaml_paths:
        try:
            if path.stat().st_size > 2 * 1024 * 1024:
                continue
            data = yaml.safe_load(path.read_text(encoding="utf-8-sig", errors="replace"))
            if not isinstance(data, dict):
                continue
            names = data.get("names", data.get("classes"))
            if isinstance(names, list):
                mapping = {str(index): str(name) for index, name in enumerate(names)}
            elif isinstance(names, dict):
                mapping = {str(key): str(value) for key, value in names.items()}
            else:
                continue
            if mapping:
                dataset_name = _dataset_for_path(path, datasets_root)
                if path == external_config:
                    dataset_name = "DRISHTI (external comparator)"
                class_maps[dataset_name] = mapping
        except (OSError, ValueError, yaml.YAMLError) as exc:
            logging.warning("Could not parse class configuration %s: %s", path, exc)
    return class_maps


def _counter_to_dict(counter: Counter) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}


def _image_statistics(records: list[dict]) -> dict[str, Any]:
    usable = [
        row for row in records
        if row.get("file_type") == "image"
        and row.get("read_status") in {"ok", "metadata_only_large"}
        and not _candidate_mask(Path(row["absolute_path"]))
    ]
    unreadable = [
        row for row in records
        if row.get("file_type") == "image"
        and row.get("read_status") == "unreadable"
        and not _candidate_mask(Path(row["absolute_path"]))
    ]
    widths = [int(row["image_width"]) for row in usable if row.get("image_width")]
    heights = [int(row["image_height"]) for row in usable if row.get("image_height")]
    ratios = [float(row["aspect_ratio"]) for row in usable if row.get("aspect_ratio")]
    sizes = [int(row["file_size_bytes"]) for row in usable]
    resolution_counts = Counter(
        f"{row['image_width']}x{row['image_height']}" for row in usable
    )
    return {
        "image_count": len(usable),
        "candidate_mask_files_excluded_from_image_count": sum(
            1 for row in records
            if row.get("file_type") == "image"
            and _candidate_mask(Path(row["absolute_path"]))
        ),
        "image_count_by_extension": _counter_to_dict(
            Counter(Path(row["absolute_path"]).suffix.casefold() for row in usable)
        ),
        "image_count_by_detected_format": _counter_to_dict(
            Counter(row.get("image_format") or "unknown" for row in usable)
        ),
        "image_count_by_mode": _counter_to_dict(
            Counter(row.get("image_mode") or "unknown" for row in usable)
        ),
        "channel_distribution": _counter_to_dict(
            Counter(row.get("image_channels") or "unknown" for row in usable)
        ),
        "bit_depth_distribution": _counter_to_dict(
            Counter(str(row.get("bit_depth") or "unknown") for row in usable)
        ),
        "dimension_summary": {
            "min_width": min(widths) if widths else None,
            "max_width": max(widths) if widths else None,
            "mean_width": statistics.fmean(widths) if widths else None,
            "min_height": min(heights) if heights else None,
            "max_height": max(heights) if heights else None,
            "mean_height": statistics.fmean(heights) if heights else None,
            "min_aspect_ratio": min(ratios) if ratios else None,
            "max_aspect_ratio": max(ratios) if ratios else None,
            "mean_aspect_ratio": statistics.fmean(ratios) if ratios else None,
        },
        "file_size_summary_bytes": {
            "min": min(sizes) if sizes else None,
            "max": max(sizes) if sizes else None,
            "mean": statistics.fmean(sizes) if sizes else None,
            "median": statistics.median(sizes) if sizes else None,
        },
        "resolution_distribution": _counter_to_dict(resolution_counts),
        "corrupted_or_unreadable_count": len(unreadable),
        "metadata_only_large_count": sum(
            1 for row in records
            if row.get("file_type") == "image"
            and row.get("read_status") == "metadata_only_large"
            and not _candidate_mask(Path(row["absolute_path"]))
        ),
        "unreadable_examples": [
            {"path": row["relative_path"], "error": row.get("error")}
            for row in unreadable[:100]
        ],
    }


def _image_is_under_label_dir(row: dict) -> bool:
    return any(
        part.casefold() in {"labels", "label", "masks", "mask", "segmentation", "segmentations"}
        for part in Path(row["absolute_path"]).parts
    )


def _mask_statistics(dataset_records: list[dict]) -> dict[str, Any]:
    images = [
        row for row in dataset_records
        if row.get("file_type") == "image"
        and row.get("read_status") in {"ok", "metadata_only_large"}
    ]
    masks = [
        row for row in dataset_records
        if row.get("file_type") == "image"
        and _candidate_mask(Path(row["absolute_path"]))
    ]
    sources = [row for row in images if not _candidate_mask(Path(row["absolute_path"]))]
    source_stems = Counter(Path(row["absolute_path"]).stem.casefold() for row in sources)
    paired = []
    unpaired = []
    value_counts: Counter[str] = Counter()
    empty_count = 0
    binary_count = 0
    multiclass_count = 0
    unknown_value_count = 0
    for mask in masks:
        stem = Path(mask["absolute_path"]).stem.casefold()
        if source_stems[stem]:
            paired.append(mask)
        else:
            unpaired.append(mask)
        values = mask.get("mask_values")
        if not values or values.get("unique_values") is None:
            unknown_value_count += 1
            continue
        count = int(values["unique_values"])
        if values.get("empty"):
            empty_count += 1
        if count <= 2:
            binary_count += 1
        elif count > 2:
            multiclass_count += 1
        for value in values.get("values", []):
            value_counts[str(value)] += 1
    return {
        "candidate_mask_count": len(masks),
        "paired_mask_count_by_matching_stem": len(paired),
        "unpaired_mask_count": len(unpaired),
        "binary_or_two_value_mask_count": binary_count,
        "multivalue_mask_count": multiclass_count,
        "empty_mask_count": empty_count,
        "mask_value_inspection_incomplete_count": unknown_value_count,
        "distinct_pixel_values_seen": sorted(
            (int(value) for value in value_counts), key=int
        ),
        "pairing_method": "basename stem only; verify path/split and modality before training",
        "unpaired_examples": [row["relative_path"] for row in unpaired[:50]],
        "interpretation_warning": (
            "A candidate file in a labels/masks/segmentation directory is not "
            "automatically a valid sonar segmentation mask. Confirm its modality "
            "and semantics against the dataset documentation."
        ),
    }


def _parse_yolo_file(path: Path) -> dict[str, Any]:
    result = {
        "format": "YOLO TXT",
        "instances": 0,
        "classes": Counter(),
        "empty": False,
        "malformed_lines": [],
        "invalid_coordinates": [],
        "bbox_instances": 0,
        "polygon_instances": 0,
    }
    try:
        content = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        result["malformed_lines"].append(f"read error: {exc}")
        return result
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    result["empty"] = not lines
    for line_number, line in enumerate(lines, start=1):
        tokens = line.split()
        try:
            class_number = int(tokens[0])
            values = [float(value) for value in tokens[1:]]
            if class_number < 0:
                raise ValueError("negative class id")
        except (ValueError, IndexError):
            result["malformed_lines"].append(f"line {line_number}: invalid class or numeric values")
            continue
        result["classes"][str(class_number)] += 1
        result["instances"] += 1
        if len(values) == 4:
            result["bbox_instances"] += 1
            cx, cy, width, height = values
            if not all(math.isfinite(value) for value in values):
                result["invalid_coordinates"].append(f"line {line_number}: non-finite value")
            elif not all(0 <= value <= 1 for value in values) or width <= 0 or height <= 0:
                result["invalid_coordinates"].append(f"line {line_number}: value outside normalized bounds or non-positive size")
            elif cx - width / 2 < 0 or cy - height / 2 < 0 or cx + width / 2 > 1 or cy + height / 2 > 1:
                result["invalid_coordinates"].append(f"line {line_number}: bounding box extends outside image")
        elif len(values) >= 6 and len(values) % 2 == 0:
            result["polygon_instances"] += 1
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
                result["invalid_coordinates"].append(f"line {line_number}: polygon coordinate outside [0,1] or non-finite")
        else:
            result["malformed_lines"].append(
                f"line {line_number}: expected 4 box values or an even polygon coordinate list"
            )
    return result


def _load_json(path: Path) -> Any:
    if path.stat().st_size > 100 * 1024 * 1024:
        raise ValueError("JSON file exceeds 100 MiB safety limit")
    return json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))


def _parse_coco(path: Path, image_records: list[dict]) -> dict[str, Any]:
    data = _load_json(path)
    if not isinstance(data, dict) or not {"images", "annotations", "categories"}.issubset(data):
        return {}
    categories = {
        str(category.get("id")): str(category.get("name", f"class_{category.get('id')}"))
        for category in data.get("categories", [])
        if isinstance(category, dict)
    }
    images_by_id = {
        str(image.get("id")): image
        for image in data.get("images", [])
        if isinstance(image, dict)
    }
    available = {
        row["absolute_path"].replace("\\", "/").casefold(): row
        for row in image_records
    }
    available_basenames = {
        Path(row["absolute_path"]).name.casefold()
        for row in image_records
    }
    missing_references = []
    for image in data.get("images", []):
        file_name = str(image.get("file_name", ""))
        normalized = file_name.replace("\\", "/").lstrip("./").casefold()
        if not any(path.endswith("/" + normalized) or path == normalized for path in available):
            if Path(file_name).name.casefold() not in available_basenames:
                missing_references.append(file_name)
    class_counts: Counter[str] = Counter()
    invalid_boxes = []
    segmentation_annotations = 0
    for annotation in data.get("annotations", []):
        if not isinstance(annotation, dict):
            continue
        category_id = str(annotation.get("category_id", "unknown"))
        class_counts[categories.get(category_id, f"class_{category_id}")] += 1
        if annotation.get("segmentation"):
            segmentation_annotations += 1
        bbox = annotation.get("bbox")
        image = images_by_id.get(str(annotation.get("image_id")))
        if isinstance(bbox, list) and len(bbox) >= 4:
            x, y, width, height = bbox[:4]
            if (
                not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (x, y, width, height))
                or width <= 0
                or height <= 0
            ):
                invalid_boxes.append(annotation.get("id"))
            elif image and (
                x < 0 or y < 0
                or x + width > float(image.get("width", math.inf))
                or y + height > float(image.get("height", math.inf))
            ):
                invalid_boxes.append(annotation.get("id"))
    return {
        "format": "COCO JSON",
        "annotation_file": str(path),
        "image_count": len(data.get("images", [])),
        "annotation_count": len(data.get("annotations", [])),
        "category_map": categories,
        "class_counts": dict(class_counts),
        "segmentation_annotation_count": segmentation_annotations,
        "missing_image_reference_count": len(missing_references),
        "missing_image_reference_examples": missing_references[:50],
        "invalid_bbox_count": len(invalid_boxes),
        "invalid_bbox_examples": invalid_boxes[:50],
    }


def _annotation_statistics(
    dataset_records: list[dict],
    class_map: dict[str, str],
) -> dict[str, Any]:
    images = [
        row for row in dataset_records
        if row.get("file_type") == "image"
        and row.get("read_status") in {"ok", "metadata_only_large"}
        and not _candidate_mask(Path(row["absolute_path"]))
    ]
    image_stems = Counter(Path(row["absolute_path"]).stem.casefold() for row in images)
    yolo_files = [
        Path(row["absolute_path"])
        for row in dataset_records
        if Path(row["absolute_path"]).suffix.casefold() == ".txt"
        and any(
            _is_label_path_part(part)
            for part in Path(row["absolute_path"]).parts
        )
    ]
    yolo_classes: Counter[str] = Counter()
    yolo_lines = 0
    yolo_malformed = []
    yolo_invalid = []
    yolo_empty = 0
    yolo_bbox_count = 0
    yolo_polygon_count = 0
    annotated_stems: set[str] = set()
    for path in yolo_files:
        parsed = _parse_yolo_file(path)
        yolo_classes.update(parsed["classes"])
        yolo_lines += parsed["instances"]
        yolo_bbox_count += parsed["bbox_instances"]
        yolo_polygon_count += parsed["polygon_instances"]
        if parsed["empty"]:
            yolo_empty += 1
        if parsed["instances"]:
            annotated_stems.add(path.stem.casefold())
        yolo_malformed.extend(
            f"{_normal_relative(path, PROJECT_ROOT)}: {issue}"
            for issue in parsed["malformed_lines"]
        )
        yolo_invalid.extend(
            f"{_normal_relative(path, PROJECT_ROOT)}: {issue}"
            for issue in parsed["invalid_coordinates"]
        )

    coco_reports = []
    voc_class_counts: Counter[str] = Counter()
    voc_objects = 0
    voc_malformed = []
    labelme_class_counts: Counter[str] = Counter()
    labelme_shape_count = 0
    labelme_file_count = 0
    generic_annotation_count = 0
    for row in dataset_records:
        path = Path(row["absolute_path"])
        suffix = path.suffix.casefold()
        if suffix == ".json" and row.get("file_type") in {"annotation", "metadata"}:
            try:
                data = _load_json(path)
                if isinstance(data, dict) and {"images", "annotations", "categories"}.issubset(data):
                    report = _parse_coco(path, images)
                    if report:
                        coco_reports.append(report)
                        generic_annotation_count += 1
                elif isinstance(data, dict) and isinstance(data.get("shapes"), list):
                    generic_annotation_count += 1
                    labelme_file_count += 1
                    for shape in data["shapes"]:
                        if isinstance(shape, dict):
                            labelme_class_counts[str(shape.get("label", "unknown"))] += 1
                            labelme_shape_count += 1
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                voc_malformed.append(f"{_normal_relative(path, PROJECT_ROOT)}: {exc}")
        elif suffix == ".xml" and row.get("file_type") == "annotation":
            try:
                root = ET.parse(path).getroot()
                if root.tag.split("}")[-1].casefold() != "annotation":
                    continue
                generic_annotation_count += 1
                for obj in root.findall(".//object"):
                    name = obj.findtext("name") or "unknown"
                    voc_class_counts[name] += 1
                    voc_objects += 1
                    box = obj.find("bndbox")
                    if box is None:
                        voc_malformed.append(f"{_normal_relative(path, PROJECT_ROOT)}: object missing bndbox")
                        continue
                    values = [box.findtext(tag) for tag in ("xmin", "ymin", "xmax", "ymax")]
                    try:
                        coordinates = [float(value) for value in values]
                        if not all(math.isfinite(value) for value in coordinates):
                            raise ValueError("non-finite coordinate")
                    except (TypeError, ValueError) as exc:
                        voc_malformed.append(f"{_normal_relative(path, PROJECT_ROOT)}: invalid bndbox: {exc}")
            except (OSError, ET.ParseError) as exc:
                voc_malformed.append(f"{_normal_relative(path, PROJECT_ROOT)}: {exc}")

    yolo_labeled_count = sum(
        1 for row in images if Path(row["absolute_path"]).stem.casefold() in annotated_stems
    )
    class_names = {
        str(class_id): class_map.get(str(class_id), f"class_{class_id}")
        for class_id in sorted(yolo_classes, key=lambda value: int(value) if value.isdigit() else value)
    }
    return {
        "annotation_file_count": len(yolo_files) + generic_annotation_count,
        "annotation_formats": {
            "YOLO TXT files": len(yolo_files),
            "COCO JSON files": len(coco_reports),
            "Pascal VOC XML files": sum(
                1 for row in dataset_records
                if Path(row["absolute_path"]).suffix.casefold() == ".xml"
                and any(
                    part.casefold() in {"annotation", "annotations", "label", "labels"}
                    for part in Path(row["absolute_path"]).parts
                )
            ),
            "LabelMe JSON files": labelme_file_count,
        },
        "class_map_from_configuration": class_map,
        "yolo_class_ids": sorted(yolo_classes, key=lambda value: int(value) if value.isdigit() else value),
        "yolo_class_names": class_names,
        "yolo_instance_count": yolo_lines,
        "yolo_bbox_instance_count": yolo_bbox_count,
        "yolo_polygon_instance_count": yolo_polygon_count,
        "yolo_instance_count_by_class_id": _counter_to_dict(yolo_classes),
        "yolo_empty_label_file_count": yolo_empty,
        "yolo_malformed_line_count": len(yolo_malformed),
        "yolo_malformed_examples": yolo_malformed[:100],
        "yolo_invalid_coordinate_count": len(yolo_invalid),
        "yolo_invalid_coordinate_examples": yolo_invalid[:100],
        "yolo_image_count": len(images),
        "yolo_images_with_nonempty_label_files": yolo_labeled_count,
        "yolo_images_without_nonempty_label_files": max(0, len(images) - yolo_labeled_count),
        "coco": coco_reports,
        "pascal_voc_object_count_by_class": dict(voc_class_counts),
        "pascal_voc_object_count": voc_objects,
        "labelme_shape_count_by_class": dict(labelme_class_counts),
        "labelme_shape_count": labelme_shape_count,
        "malformed_or_unreadable_annotation_examples": voc_malformed[:100],
    }


def _archive_dataset_name(path: Path) -> str:
    return ARCHIVE_DATASETS.get(path.name.casefold(), "Unclassified archive")


def _archive_type(path: Path) -> str:
    name = path.name.casefold()
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        return "TAR.GZ"
    return path.suffix.lstrip(".").upper()


def _classify_member(name: str) -> str:
    suffix = PurePosixPath(name).suffix.casefold()
    lower = name.casefold()
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in {".txt", ".xml", ".json", ".jsonl", ".csv"} and any(
        token in lower for token in ("label", "annotation", "dataset", "metadata")
    ):
        return "annotation" if any(token in lower for token in ("label", "annotation")) else "metadata"
    if suffix in {".txt", ".xml", ".json", ".jsonl", ".csv"} and any(
        token in part.casefold() for part in PurePosixPath(name).parts for token in ("label", "annotation", "mask")
    ):
        return "annotation"
    if PurePosixPath(name).name.casefold().startswith(("readme", "license", "licence")):
        return "documentation"
    if suffix in {".xml", ".csv", ".json", ".yaml", ".yml"}:
        return "metadata"
    return "other"


def _archive_match(
    archive_path: Path,
    members: list[dict],
    dataset_records: list[dict],
    datasets_root: Path,
) -> dict[str, Any]:
    dataset_name = _archive_dataset_name(archive_path)
    expected = [member for member in members if not member["is_dir"]]
    if dataset_name.startswith("NOAA"):
        return {"status": "not_applicable: supporting metadata archive"}

    target_records = [
        row for row in dataset_records
        if row.get("dataset_name") == dataset_name
        and row.get("file_type") != "archive"
        and Path(row["absolute_path"]).is_relative_to(datasets_root)
    ]
    candidate_roots: set[Path] = set()
    try:
        candidate_roots.update(
            child for child in datasets_root.iterdir()
            if child.is_dir() and DATASET_NAMES.get(child.name.casefold()) == dataset_name
        )
    except OSError:
        pass
    for row in target_records:
        file_path = Path(row["absolute_path"])
        try:
            relative = file_path.relative_to(datasets_root)
        except ValueError:
            continue
        top_root = datasets_root / relative.parts[0]
        candidate_roots.add(top_root)
        if len(relative.parts) > 2:
            candidate_roots.add(top_root / relative.parts[1])
    best: dict[str, Any] = {"status": "no extracted counterpart"}
    for root in candidate_roots:
        extracted = {}
        for row in target_records:
            file_path = Path(row["absolute_path"])
            if file_path == root or root not in file_path.parents:
                continue
            relative = file_path.relative_to(root).as_posix().casefold()
            extracted[(relative, row["file_size_bytes"], row.get("crc32"))] = row
        for strip_count in range(0, 4):
            normalized = []
            for member in expected:
                parts = PurePosixPath(member["name"]).parts
                if len(parts) <= strip_count:
                    continue
                relative = PurePosixPath(*parts[strip_count:]).as_posix().casefold()
                normalized.append((relative, member["size"], member.get("crc32")))
            matched = sum(1 for entry in normalized if entry in extracted)
            missing = len(normalized) - matched
            extra = max(0, len(extracted) - matched)
            score = (matched, -missing, -extra)
            if score > tuple(best.get("_score", (-1, 0, 0))):
                best = {
                    "_score": score,
                    "status": "exact member-path/size/CRC match"
                    if missing == 0 and extra == 0
                    else "partial or different extracted contents",
                    "extracted_root": _normal_relative(root, datasets_root),
                    "archive_prefix_components_stripped": strip_count,
                    "archive_regular_file_count": len(normalized),
                    "extracted_file_count": len(extracted),
                    "matched_file_count": matched,
                    "archive_members_missing_from_extraction": missing,
                    "extracted_files_not_in_archive": extra,
                }
    best.pop("_score", None)
    return best


def _inspect_zip(
    path: Path,
    dataset_records: list[dict],
    datasets_root: Path,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "filename": path.name,
        "archive_type": "ZIP",
        "compressed_size_bytes": path.stat().st_size,
        "member_count": None,
        "directory_count": None,
        "uncompressed_size_bytes": None,
        "member_images": 0,
        "member_annotations": 0,
        "member_metadata": 0,
        "member_documentation": 0,
        "unsafe_member_path_count": 0,
        "structure_sample": [],
        "crc_check_status": "not started",
        "crc_error": None,
        "extraction_comparison": None,
    }
    members: list[dict] = []
    try:
        with zipfile.ZipFile(path, "r") as archive:
            infos = archive.infolist()
            result["member_count"] = sum(not info.is_dir() for info in infos)
            result["directory_count"] = sum(info.is_dir() for info in infos)
            result["uncompressed_size_bytes"] = sum(info.file_size for info in infos if not info.is_dir())
            type_counts = Counter()
            for info in infos:
                unsafe = PurePosixPath(info.filename.replace("\\", "/")).is_absolute() or ".." in PurePosixPath(
                    info.filename.replace("\\", "/")
                ).parts
                if unsafe:
                    result["unsafe_member_path_count"] += 1
                kind = _classify_member(info.filename)
                if not info.is_dir():
                    type_counts[kind] += 1
                members.append(
                    {
                        "name": info.filename,
                        "size": info.file_size,
                        "crc32": info.CRC,
                        "is_dir": info.is_dir(),
                        "kind": kind,
                    }
                )
            result.update(
                member_images=type_counts["image"],
                member_annotations=type_counts["annotation"],
                member_metadata=type_counts["metadata"],
                member_documentation=type_counts["documentation"],
                structure_sample=[info.filename for info in infos[:30]],
            )
            read_errors = []
            for index, info in enumerate(infos, start=1):
                if info.is_dir():
                    continue
                try:
                    with archive.open(info, "r") as member:
                        while member.read(CHUNK_SIZE):
                            pass
                except (
                    OSError,
                    RuntimeError,
                    zipfile.BadZipFile,
                    EOFError,
                    zlib.error,
                    NotImplementedError,
                ) as exc:
                    read_errors.append(f"{info.filename}: {type(exc).__name__}: {exc}")
                if index % 500 == 0:
                    logging.info("CRC-reading %s member %d/%d", path.name, index, len(infos))
            result["crc_check_status"] = "passed" if not read_errors else "failed"
            result["crc_error_examples"] = read_errors[:30]
    except (
        OSError,
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        zlib.error,
        NotImplementedError,
    ) as exc:
        result["crc_check_status"] = "unreadable"
        result["crc_error"] = f"{type(exc).__name__}: {exc}"
        return result
    result["extraction_comparison"] = _archive_match(path, members, dataset_records, datasets_root)
    return result


def _inspect_noaa_sidecar(
    archive: tarfile.TarFile,
    member: tarfile.TarInfo,
) -> dict[str, Any]:
    selected_tags = {
        "title",
        "begtime",
        "endtime",
        "westbc",
        "eastbc",
        "northbc",
        "southbc",
        "latres",
        "longres",
        "geogunit",
        "geogdn",
        "geogname",
        "geogcsn",
        "horizdn",
        "horizcsn",
        "semiaxis",
        "depthdn",
        "depthres",
        "depthdu",
        "depthem",
        "resdesc",
    }
    try:
        if member.size > 10 * 1024 * 1024:
            raise ValueError("sidecar exceeds 10 MiB safety limit")
        stream = archive.extractfile(member)
        if stream is None:
            raise ValueError("member payload is unavailable")
        with stream:
            content = stream.read(10 * 1024 * 1024 + 1)
        root = ET.fromstring(content)
        fields: dict[str, list[str]] = defaultdict(list)
        for element in root.iter():
            tag = element.tag.split("}")[-1].casefold()
            value = " ".join((element.text or "").split())
            if tag in selected_tags and value:
                fields[tag].append(value)
        return {
            "member_name": member.name,
            "status": "parsed",
            "fields": dict(fields),
        }
    except (OSError, EOFError, tarfile.TarError, ET.ParseError, ValueError) as exc:
        return {
            "member_name": member.name,
            "status": f"parse error: {type(exc).__name__}: {exc}",
            "fields": {},
        }


def _inspect_tar_gz(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "filename": path.name,
        "archive_type": "TAR.GZ",
        "compressed_size_bytes": path.stat().st_size,
        "member_count": None,
        "directory_count": None,
        "uncompressed_size_bytes": None,
        "member_images": 0,
        "member_annotations": 0,
        "member_metadata": 0,
        "member_documentation": 0,
        "structure_sample": [],
        "stream_check_status": "not started",
        "stream_error": None,
    }
    try:
        with tarfile.open(path, "r:gz") as archive:
            members = archive.getmembers()
            files = [member for member in members if member.isfile()]
            counts = Counter(_classify_member(member.name) for member in files)
            result.update(
                member_count=len(files),
                directory_count=sum(member.isdir() for member in members),
                uncompressed_size_bytes=sum(member.size for member in files),
                member_images=counts["image"],
                member_annotations=counts["annotation"],
                member_metadata=counts["metadata"],
                member_documentation=counts["documentation"],
                structure_sample=[member.name for member in members[:30]],
            )
            matching_sidecars = [
                member for member in files
                if "line_411" in member.name.casefold()
                and "all_metadata.xml" in member.name.casefold()
            ]
            if matching_sidecars:
                result["matching_xyz_sidecar"] = _inspect_noaa_sidecar(
                    archive, matching_sidecars[0]
                )
            try:
                for member in files:
                    stream = archive.extractfile(member)
                    if stream is None:
                        continue
                    with stream:
                        while stream.read(CHUNK_SIZE):
                            pass
                result["stream_check_status"] = "passed; all regular members streamed"
            except (OSError, EOFError, tarfile.TarError) as exc:
                result["stream_check_status"] = "failed"
                result["stream_error"] = f"{type(exc).__name__}: {exc}"
    except (OSError, tarfile.TarError) as exc:
        result["stream_check_status"] = "unreadable"
        result["stream_error"] = f"{type(exc).__name__}: {exc}"
    return result


def _inspect_archives(
    files: list[Path],
    dataset_records: list[dict],
    datasets_root: Path,
) -> list[dict[str, Any]]:
    reports = []
    for path in files:
        lower = path.name.casefold()
        if lower.endswith(".zip"):
            report = _inspect_zip(path, dataset_records, datasets_root)
        elif lower.endswith((".tar.gz", ".tgz")):
            report = _inspect_tar_gz(path)
        elif lower.endswith(".rar"):
            report = {
                "filename": path.name,
                "archive_type": "RAR",
                "compressed_size_bytes": path.stat().st_size,
                "member_count": None,
                "directory_count": None,
                "uncompressed_size_bytes": None,
                "member_images": None,
                "member_annotations": None,
                "member_metadata": None,
                "member_documentation": None,
                "inspection_status": (
                    "not inspectable: no RAR parser or 7-Zip/UnRAR/bsdtar executable "
                    "is available; an extracted SeaClear folder is present, but "
                    "archive-to-extraction equivalence cannot be verified"
                ),
            }
        else:
            report = {
                "filename": path.name,
                "archive_type": _archive_type(path),
                "compressed_size_bytes": path.stat().st_size,
                "inspection_status": "unsupported archive type",
            }
        reports.append(report)
        logging.info("Archive inspection complete: %s", path.name)
    return reports


def _parse_noaa(
    records: list[dict],
    datasets_root: Path,
    archives: list[dict],
) -> dict[str, Any]:
    xyz = next(
        (
            Path(row["absolute_path"])
            for row in records
            if Path(row["absolute_path"]).name.casefold() == "kingmanpalmyra_line_411.xyz.mb162"
        ),
        None,
    )
    xml = next(
        (
            Path(row["absolute_path"])
            for row in records
            if Path(row["absolute_path"]).name.casefold() == "rb1601_multibeam.xml"
        ),
        None,
    )
    result: dict[str, Any] = {
        "xyz_file": _normal_relative(xyz, PROJECT_ROOT) if xyz else None,
        "xyz_status": "missing" if xyz is None else "not parsed",
        "xyz_lines": 0,
        "xyz_blank_lines": 0,
        "xyz_header_lines": 0,
        "xyz_invalid_lines": 0,
        "xyz_column_count_distribution": {},
        "xyz_missing_value_rows": 0,
        "xyz_column_ranges": {},
        "xyz_bounds_interpretation": (
            "Column positions and units are not assigned without supporting metadata."
        ),
        "xml_file": _normal_relative(xml, PROJECT_ROOT) if xml else None,
        "xml_status": "missing" if xml is None else "not parsed",
        "xml_text_evidence": [],
    }
    sidecar_archive = next(
        (
            archive for archive in archives
            if archive.get("archive_type") == "TAR.GZ"
            and archive.get("matching_xyz_sidecar")
        ),
        None,
    )
    matching_sidecar = (
        sidecar_archive["matching_xyz_sidecar"] if sidecar_archive else None
    )
    result["xyz_matching_sidecar"] = matching_sidecar
    if xyz:
        column_counts: Counter[int] = Counter()
        minima: dict[int, float] = {}
        maxima: dict[int, float] = {}
        missing_rows = 0
        try:
            with xyz.open("r", encoding="utf-8-sig", errors="replace") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        result["xyz_blank_lines"] += 1
                        continue
                    tokens = stripped.split()
                    try:
                        values = [float(token) for token in tokens]
                    except ValueError:
                        result["xyz_header_lines"] += 1
                        continue
                    result["xyz_lines"] += 1
                    column_counts[len(values)] += 1
                    if any(not math.isfinite(value) for value in values):
                        missing_rows += 1
                    for index, value in enumerate(values):
                        if math.isfinite(value):
                            minima[index] = min(minima.get(index, value), value)
                            maxima[index] = max(maxima.get(index, value), value)
            result.update(
                xyz_status="parsed",
                xyz_column_count_distribution=_counter_to_dict(column_counts),
                xyz_missing_value_rows=missing_rows,
                xyz_invalid_lines=result["xyz_header_lines"],
                xyz_column_ranges={
                    str(index + 1): {"min": minima[index], "max": maxima[index]}
                    for index in sorted(minima)
                },
            )
        except OSError as exc:
            result["xyz_status"] = f"read error: {type(exc).__name__}: {exc}"
    if xml:
        try:
            root = ET.parse(xml).getroot()
            texts = [
                (element.tag.split("}")[-1], (element.text or "").strip())
                for element in root.iter()
                if (element.text or "").strip()
            ]
            selected = []
            for tag, text in texts:
                if re.search(
                    r"CRS|coordinate|reference|projection|EPSG|longitude|latitude|depth|RB1601|NOAA|westBound|eastBound|northBound|southBound",
                    tag + " " + text,
                    re.IGNORECASE,
                ):
                    selected.append({"tag": tag, "text": text[:500]})
            result["xml_status"] = "parsed"
            result["xml_text_evidence"] = selected[:100]
            joined = " ".join(entry["text"] for entry in selected)
            crs_codes = re.findall(
                r"\bEPSG(?:::\s*|:\s*|\s+)(\d{3,6})\b",
                joined,
                re.IGNORECASE,
            )
            crs_codes = [f"EPSG:{code}" for code in crs_codes]
            result["coordinate_reference_evidence"] = sorted(set(crs_codes))
            result["crs_interpretation"] = (
                "An explicit EPSG identifier was found in the selected XML metadata."
                if crs_codes
                else "No explicit EPSG identifier was found in inspected XML text; CRS remains unverified."
            )
        except (OSError, ET.ParseError) as exc:
            result["xml_status"] = f"parse error: {type(exc).__name__}: {exc}"
    result["tar_archive_note"] = (
        "The v1_file_metadata.tar.gz archive is inspected separately; it contains "
        "XML sidecar metadata and is not assumed to describe only the supplied XYZ file."
    )
    if matching_sidecar and matching_sidecar.get("status") == "parsed":
        fields = matching_sidecar["fields"]
        result["xyz_coordinate_context"] = {
            "evidence": {
                key: fields[key]
                for key in (
                    "westbc",
                    "eastbc",
                    "northbc",
                    "southbc",
                    "geogunit",
                    "horizdn",
                    "latres",
                    "longres",
                    "depthdn",
                    "depthdu",
                    "depthres",
                    "depthem",
                )
                if key in fields
            },
            "interpretation": (
                "The matching line-411 sidecar reports geographic units in decimal "
                "degrees (horizontal datum WGS84) and an explicit depth coordinate "
                "in meters referenced to instantaneous sea level. The sample's three numeric ranges are "
                "consistent with longitude, latitude, and depth in that order, but "
                "the text sample and sidecar fields do not independently state XYZ "
                "column order; treat that mapping as provisional."
            ),
        }
    return result


def _license_summary(dataset_records: list[dict]) -> dict[str, Any]:
    evidence = []
    license_patterns = [
        r"CC[- ]BY[- ]SA(?:[- ]4\.0)?",
        r"CC[- ]BY[- ]NC(?:[- ]SA)?(?:[- ]\d(?:\.\d)?)?",
        r"CC[- ]BY(?:[- ]\d(?:\.\d)?)?",
        r"Creative Commons[^.\n]{0,100}",
        r"\bMIT License\b",
        r"\bApache License(?:,? Version [0-9.]+)?",
        r"\bGNU (?:General Public|Lesser General Public) License[^.\n]{0,100}",
        r"\bODbL\b",
        r"\bPublic Domain\b",
    ]
    candidates = []
    for row in dataset_records:
        path = Path(row["absolute_path"])
        lower = path.name.casefold()
        if lower.startswith(("readme", "license", "licence", "citation", "notice")) or path.suffix.casefold() in {
            ".md",
            ".txt",
        } and any(part.casefold() in {"docs", "documentation"} for part in path.parts):
            candidates.append(path)
    for path in candidates:
        try:
            if path.stat().st_size > 5 * 1024 * 1024:
                continue
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            for pattern in license_patterns:
                for match in re.finditer(pattern, text, re.IGNORECASE):
                    evidence.append(
                        {
                            "file": _normal_relative(path, PROJECT_ROOT),
                            "matched_text": match.group(0)[:200],
                            "context": text[max(0, match.start() - 150) : match.end() + 150].replace("\n", " ")[:500],
                        }
                    )
        except OSError as exc:
            logging.warning("Could not inspect provenance file %s: %s", path, exc)
    return {
        "license": "UNKNOWN" if not evidence else "License-like terms found; verify scope and dataset applicability",
        "license_evidence": evidence[:100],
        "local_documentation_files": [
            _normal_relative(path, PROJECT_ROOT) for path in candidates[:100]
        ],
        "warning": (
            "A repository/code license is not automatically a license for its data. "
            "The audit only reports local evidence and does not infer a license where none was found."
        ),
    }


def _dataset_modalities(dataset_name: str, records: list[dict], annotations: dict, masks: dict) -> list[str]:
    paths = [row["relative_path"].casefold() for row in records]
    modalities = []
    if any("sss_" in path or "sonar" in path or "sidescan" in path or "side_scan" in path for path in paths):
        modalities.append("side-scan sonar imagery")
    if any("camera" in path or "\\cam0_" in path or "\\cam1_" in path or "/cam0_" in path or "/cam1_" in path for path in paths):
        modalities.append("underwater camera imagery")
    if dataset_name.startswith("SeaClear Marine"):
        modalities.append("underwater camera imagery (dataset README)")
    if dataset_name.startswith("SeaClear2.0"):
        modalities.append("camera and sonar image directories")
    if dataset_name == "AI4Shipwrecks":
        modalities.append("side-scan sonar imagery (dataset naming/context)")
        if masks.get("candidate_mask_count"):
            modalities.append("candidate pixel masks; semantics require confirmation")
    if dataset_name.startswith("NOAA RB1601 bathymetry"):
        modalities.append("multibeam XYZ soundings / bathymetric data")
    if dataset_name.startswith("NOAA RB1601"):
        modalities.append("survey metadata")
    if not modalities and any(row.get("file_type") == "image" for row in records):
        modalities.append("image modality not verified")
    return list(dict.fromkeys(modalities))


def _dataset_flags(
    dataset_name: str,
    records: list[dict],
    annotations: dict,
    masks: dict,
    noaa: dict,
) -> dict[str, Any]:
    paths = [row["relative_path"].casefold() for row in records]
    images = [
        row for row in records
        if row.get("file_type") == "image"
        and row.get("read_status") in {"ok", "metadata_only_large"}
        and not _candidate_mask(Path(row["absolute_path"]))
    ]
    yolo = annotations.get("yolo_instance_count", 0) > 0
    coco_boxes = any(report.get("annotation_count", 0) for report in annotations.get("coco", []))
    masks_ready = masks.get("paired_mask_count_by_matching_stem", 0) > 0
    has_camera = any("camera" in path or "cam0_" in path or "cam1_" in path for path in paths)
    has_sonar = any("sonar" in path or "sss_" in path for path in paths)
    has_navigation = any(
        path.endswith((".csv", ".yaml", ".yml"))
        and any(word in path for word in ("depth", "altitude", "estimatedstate", "angularvelocity", "acceleration", "config"))
        for path in paths
    )
    has_point_cloud = (
        noaa.get("xyz_status") == "parsed"
        and dataset_name == "NOAA RB1601 bathymetry sample"
    )
    has_coco_class_labels = bool(annotations.get("coco", []))
    class_labels = yolo or coco_boxes or bool(annotations.get("pascal_voc_object_count"))
    return {
        "image_count": len(images),
        "has_images": bool(images),
        "has_yolo_annotations": yolo,
        "has_coco_annotations": coco_boxes,
        "has_class_labels": class_labels,
        "has_paired_masks": masks_ready,
        "has_camera": has_camera,
        "has_sonar": has_sonar,
        "has_navigation": has_navigation,
        "has_point_cloud": has_point_cloud,
        "has_multiple_survey_scenes": dataset_name in {
            "SeaClear Marine Debris Dataset",
            "SubPipeMini",
            "SubPipeMini2",
        },
        "has_repeat_survey_evidence": False,
        "has_coco_segmentation": any(
            report.get("segmentation_annotation_count", 0) for report in annotations.get("coco", [])
        ),
        "has_calibration_config": any("config.yaml" in path for path in paths),
        "has_official_split_folders": any(
            re.search(r"/(train|test|val|validation)(/|$)", path) for path in paths
        ),
        "coco_class_labels": has_coco_class_labels,
    }


ALGORITHMS = [
    "YOLO object detection",
    "U-Net segmentation",
    "DeepLabV3+ segmentation",
    "Convolutional Autoencoder",
    "ResNet classification",
    "EfficientNet classification",
    "Isolation Forest",
    "Image enhancement / CLAHE",
    "Image mosaicking",
    "Camera-sonar fusion",
    "SLAM",
    "Point-cloud processing",
    "Bathymetric reconstruction",
    "Seabed change detection",
    "Digital Twin visualization",
    "Confidence calibration",
    "Human-in-the-loop review",
]


def _compatibility_for_dataset(dataset_name: str, flags: dict) -> list[dict[str, str]]:
    rows = []
    for algorithm in ALGORITHMS:
        status = "NOT READY"
        missing = ""
        recommendation = ""
        trainable = "No"
        suitable = "No"
        if algorithm == "YOLO object detection":
            if flags["has_images"] and flags["has_yolo_annotations"]:
                status, trainable, suitable = "READY", "Yes, subject to split and class-map validation", "Yes"
                missing = "Confirm dataset-specific class names, split leakage, and image-label pairing."
                recommendation = "Audit annotation validity and build a scene-level validation split if no official split is usable."
            elif flags["has_images"] and flags["has_coco_annotations"]:
                status, trainable, suitable = "READY", "Yes, after COCO-to-YOLO conversion", "Yes"
                missing = "Convert COCO boxes and document category-ID mapping."
                recommendation = "Preserve the COCO source; generate a separate derived YOLO representation."
            elif flags["has_images"]:
                status, missing, recommendation = "NOT READY", "Bounding-box or instance annotations and class mapping are absent.", "Annotate objects or select a dataset with verified boxes."
            else:
                status = "NOT APPLICABLE"
                missing = "No suitable image collection is present."
        elif algorithm in {"U-Net segmentation", "DeepLabV3+ segmentation"}:
            if flags["has_images"] and flags["has_paired_masks"]:
                status, trainable, suitable = "PARTIALLY READY", "Potentially; first verify mask semantics and values", "Yes, after mask validation"
                missing = "Confirm masks correspond to the same modality, image, split, and desired classes; establish a valid split."
                recommendation = "Inspect sampled image-mask overlays, dimensions, pixel values, and leakage before training."
            elif flags["has_images"]:
                status = "NOT READY"
                missing = "Verified paired pixel-level masks for this modality were not found."
                recommendation = "Obtain or create pixel-level masks; detection boxes are not a substitute."
            else:
                status = "NOT APPLICABLE"
                missing = "No image-mask training pair is present."
        elif algorithm == "Convolutional Autoencoder":
            if flags["image_count"] >= 100:
                status, trainable, suitable = "PARTIALLY READY", "Yes, technically", "Yes"
                missing = "A trusted normal-only training set and anomaly evaluation labels are not established."
                recommendation = "Define normal/contamination policy and evaluate on held-out scenes with labeled anomalies."
            elif flags["has_images"]:
                status, trainable, suitable = "PARTIALLY READY", "Possible but data volume is small", "Yes"
                missing = "More images and a well-defined normal training distribution."
                recommendation = "Use only for exploratory reconstruction, not anomaly claims."
            else:
                status, missing = "NOT APPLICABLE", "No images available."
        elif algorithm in {"ResNet classification", "EfficientNet classification"}:
            if flags["has_images"] and flags["has_class_labels"]:
                status, trainable, suitable = "PARTIALLY READY", "Possible after deriving image-level labels", "Yes, with label transformation"
                missing = "Verified image-level class labels; object boxes/scene categories are not automatically image labels."
                recommendation = "Define image-level labeling rules or crop objects from reviewed boxes."
            elif flags["has_images"]:
                status = "NOT READY"
                missing = "Image-level class labels were not found."
                recommendation = "Create image-level labels and a scene-aware split."
            else:
                status, missing = "NOT APPLICABLE", "No images available."
        elif algorithm == "Isolation Forest":
            if flags["has_images"]:
                status, suitable = "PARTIALLY READY", "Yes, after feature extraction"
                missing = "Feature representation, normal baseline, and calibrated anomaly evaluation."
                recommendation = "Compare frozen image embeddings or hand-crafted sonar features; validate by scene."
            else:
                status, missing = "NOT APPLICABLE", "No image or numeric feature series available."
        elif algorithm == "Image enhancement / CLAHE":
            if flags["has_images"]:
                status, suitable = "READY", "Yes, as a preprocessing candidate"
                missing = "Choose modality-specific parameters and verify downstream effects; keep originals unchanged."
                recommendation = "Evaluate CLAHE on copies and measure effects on annotations and detector performance."
            else:
                status, missing = "NOT APPLICABLE", "No images available."
        elif algorithm == "Image mosaicking":
            if flags["has_sonar"] and flags["has_navigation"]:
                status, suitable = "PARTIALLY READY", "Potentially"
                missing = "Verify SSS-to-pose synchronization, sensor calibration, coordinates, and overlap."
                recommendation = "Prototype with a short line after validating timestamps and navigation conventions."
            elif flags["has_images"]:
                status, suitable = "PARTIALLY READY", "Only after georeferencing/overlap data is added"
                missing = "Sufficient overlap and camera/sonar pose or georeferencing."
                recommendation = "Do not mosaic by filename order alone."
            else:
                status, missing = "NOT APPLICABLE", "No image survey sequence."
        elif algorithm == "Camera-sonar fusion":
            if flags["has_camera"] and flags["has_sonar"] and flags["has_calibration_config"]:
                status, suitable = "PARTIALLY READY", "Potentially"
                missing = "Verified timestamp-level cross-modal matches and calibrated extrinsics."
                recommendation = "Join using measured timestamps; verify calibration against synchronized frames."
            elif flags["has_camera"] and flags["has_sonar"]:
                status, suitable = "PARTIALLY READY", "Potentially"
                missing = "Verified synchronization and sensor calibration."
                recommendation = "Create an explicit paired-observation manifest before fusion."
            else:
                status = "NOT READY" if flags["has_images"] else "NOT APPLICABLE"
                missing = "Paired camera and sonar observations were not both found."
        elif algorithm == "SLAM":
            if flags["has_navigation"] and (flags["has_camera"] or flags["has_sonar"]):
                status, suitable = "PARTIALLY READY", "For research after sensor/pose validation"
                missing = "Verified synchronized pose, sensor calibration, and SLAM-compatible observations."
                recommendation = "Validate timestamps, coordinate frames, drift, and sensor model before selecting a SLAM stack."
            else:
                status = "NOT READY" if flags["has_images"] else "NOT APPLICABLE"
                missing = "Synchronized navigation and suitable sequential imagery were not verified."
        elif algorithm == "Point-cloud processing":
            if flags["has_point_cloud"]:
                status, suitable = "READY", "Yes"
                missing = "Confirm column meanings, coordinate frame, units, and no-data conventions."
                recommendation = "Parse and validate the point cloud without changing the source XYZ."
            else:
                status, missing = "NOT APPLICABLE", "No verified point-cloud file."
        elif algorithm == "Bathymetric reconstruction":
            if flags["has_point_cloud"]:
                status, suitable = "PARTIALLY READY", "Potentially"
                missing = "Column semantics, vertical datum/units, and coordinate reference system remain to be verified."
                recommendation = "Use companion NOAA metadata to establish coordinates before gridding."
            else:
                status, missing = "NOT APPLICABLE", "No bathymetric soundings."
        elif algorithm == "Seabed change detection":
            if flags["has_repeat_survey_evidence"]:
                status, suitable = "PARTIALLY READY", "Potentially"
                missing = "Co-registered repeated surveys and uncertainty model."
                recommendation = "Validate survey dates, registration, and measurement uncertainty."
            else:
                status = "NOT READY" if flags["has_point_cloud"] else "NOT APPLICABLE"
                missing = "Repeated, co-registered survey epochs were not discovered."
        elif algorithm == "Digital Twin visualization":
            if flags["has_point_cloud"] or (flags["has_sonar"] and flags["has_navigation"]):
                status, suitable = "PARTIALLY READY", "For evidence-backed visualization"
                missing = "Verified georeferencing, calibration, and/or physical geometry remain incomplete."
                recommendation = "Clearly distinguish measured data from illustrative geometry."
            elif flags["has_images"]:
                status, suitable = "PARTIALLY READY", "For illustrative review only"
                missing = "Real-world depth, pose, and geometry are not established."
                recommendation = "Label all simulated height and geometry as illustrative."
            else:
                status, missing = "NOT APPLICABLE", "No usable spatial observations."
        elif algorithm == "Confidence calibration":
            if flags["has_yolo_annotations"] or flags["has_coco_annotations"]:
                status, suitable = "PARTIALLY READY", "Potentially on a held-out labeled split"
                missing = "A representative validation set, matching checkpoint, and calibration protocol."
                recommendation = "Evaluate calibration on held-out scenes; do not use test labels to tune thresholds."
            else:
                status = "NOT READY" if flags["has_images"] else "NOT APPLICABLE"
                missing = "Verified ground-truth labels for detector confidence calibration were not found."
        elif algorithm == "Human-in-the-loop review":
            if flags["has_images"]:
                status, suitable = "READY", "Yes, for manual review"
                missing = "Dataset-specific class guidance and reviewer protocol may be needed."
                recommendation = "Keep AI signals advisory and capture reviewer decision provenance."
            else:
                status, missing = "NOT APPLICABLE", "No reviewable observations."
        rows.append(
            {
                "algorithm": algorithm,
                "dataset_name": dataset_name,
                "readiness": status,
                "suitable_datasets": suitable,
                "required_input": _algorithm_input(algorithm),
                "available_annotations_or_metadata": _algorithm_available(algorithm, flags),
                "training_possible": trainable,
                "missing_requirements": missing,
                "recommendation": recommendation,
            }
        )
    return rows


def _algorithm_input(algorithm: str) -> str:
    return {
        "YOLO object detection": "Images plus object bounding boxes and class IDs",
        "U-Net segmentation": "Images plus pixel-level masks",
        "DeepLabV3+ segmentation": "Images plus pixel-level masks",
        "Convolutional Autoencoder": "Representative images; normal-only subset for anomaly use",
        "ResNet classification": "Images plus image-level class labels",
        "EfficientNet classification": "Images plus image-level class labels",
        "Isolation Forest": "Numeric feature vectors and a defined baseline",
        "Image enhancement / CLAHE": "Grayscale or color images",
        "Image mosaicking": "Overlapping frames plus pose/georeferencing",
        "Camera-sonar fusion": "Synchronized camera-sonar pairs and calibration",
        "SLAM": "Sequential sensor data, pose constraints, and calibration",
        "Point-cloud processing": "XYZ points and coordinate/unit metadata",
        "Bathymetric reconstruction": "Soundings plus horizontal/vertical datum and CRS",
        "Seabed change detection": "Repeated co-registered surveys",
        "Digital Twin visualization": "Spatial data, geometry, and calibration",
        "Confidence calibration": "Predictions and representative ground-truth labels",
        "Human-in-the-loop review": "Reviewable observations and decision protocol",
    }.get(algorithm, "")


def _algorithm_available(algorithm: str, flags: dict) -> str:
    evidence = []
    if flags["has_images"]:
        evidence.append(f"{flags['image_count']} readable images")
    if flags["has_yolo_annotations"]:
        evidence.append("YOLO box/polygon TXT labels")
    if flags["has_coco_annotations"]:
        evidence.append("COCO annotations")
    if flags["has_paired_masks"]:
        evidence.append("candidate masks paired by filename stem")
    if flags["has_camera"]:
        evidence.append("camera image directory")
    if flags["has_sonar"]:
        evidence.append("sonar/SSS image directory")
    if flags["has_navigation"]:
        evidence.append("navigation/sensor CSV or config")
    if flags["has_point_cloud"]:
        evidence.append("NOAA XYZ soundings")
    return "; ".join(evidence) or "No relevant data verified"


def _build_tree(datasets_root: Path) -> str:
    lines = [f"DATASET ROOT: {datasets_root}"]
    if not datasets_root.is_dir():
        return "\n".join(lines + ["[missing]"])
    for current, dirs, files in os.walk(datasets_root, followlinks=False):
        current_path = Path(current)
        dirs[:] = sorted(
            name for name in dirs
            if not (current_path / name).is_symlink()
        )
        depth = len(current_path.relative_to(datasets_root).parts)
        prefix = "  " * depth
        label = current_path.name if depth else "."
        lines.append(f"{prefix}{label}/  [{len(files)} files, {len(dirs)} subdirectories]")
        if depth <= 1:
            for name in sorted(files):
                file_path = current_path / name
                try:
                    size = file_path.stat().st_size
                except OSError:
                    size = -1
                lines.append(f"{prefix}  {name}  ({size} bytes)")
    return "\n".join(lines)


def _dataset_inventory(
    dataset_names: list[str],
    records_by_dataset: dict[str, list[dict]],
    stats_by_dataset: dict[str, dict],
    annotations_by_dataset: dict[str, dict],
    masks_by_dataset: dict[str, dict],
    licenses_by_dataset: dict[str, dict],
    archives: list[dict],
) -> list[dict[str, Any]]:
    rows = []
    for name in dataset_names:
        records = records_by_dataset.get(name, [])
        archives_for = [row["filename"] for row in archives if _archive_dataset_name(Path(row["filename"])) == name]
        image_stats = stats_by_dataset.get(name, {})
        ann = annotations_by_dataset.get(name, {})
        masks = masks_by_dataset.get(name, {})
        class_map = ann.get("class_map_from_configuration", {})
        observed = ann.get("yolo_class_names", {})
        classes = dict(class_map)
        classes.update(observed)
        for coco in ann.get("coco", []):
            classes.update(coco.get("category_map", {}))
        extensions = sorted(image_stats.get("image_count_by_extension", {}))
        modalities = _dataset_modalities(name, records, ann, masks)
        status_notes = []
        if not image_stats.get("image_count"):
            status_notes.append("No readable extracted images found.")
        if image_stats.get("corrupted_or_unreadable_count"):
            status_notes.append(
                f"{image_stats['corrupted_or_unreadable_count']} unreadable image(s)."
            )
        if name.startswith("NOAA"):
            status_notes.append("NOAA component; see NOAA-specific report.")
        rows.append(
            {
                "dataset_name": name,
                "source": _source_summary(name, licenses_by_dataset.get(name, {})),
                "modality": "; ".join(modalities) or "Unknown",
                "folder_path": "; ".join(
                    sorted(
                        {
                            Path(row["relative_path"]).parts[1]
                            if row["relative_path"].startswith("datasets/")
                            and len(Path(row["relative_path"]).parts) > 1
                            else row["relative_path"]
                            for row in records[:20]
                        }
                    )
                ),
                "archive_path": "; ".join(archives_for),
                "image_count": image_stats.get("image_count", 0),
                "annotation_count": (
                    ann.get("yolo_instance_count", 0)
                    + ann.get("pascal_voc_object_count", 0)
                    + ann.get("labelme_shape_count", 0)
                    + sum(coco.get("annotation_count", 0) for coco in ann.get("coco", []))
                ),
                "annotation_file_count": ann.get("annotation_file_count", 0),
                "mask_count": masks.get("candidate_mask_count", 0),
                "class_count": len(classes),
                "classes": "; ".join(f"{key}:{value}" for key, value in classes.items()),
                "image_formats": "; ".join(extensions),
                "annotation_formats": "; ".join(
                    key for key, count in ann.get("annotation_formats", {}).items() if count
                ),
                "average_resolution": _average_resolution(image_stats),
                "license": licenses_by_dataset.get(name, {}).get("license", "UNKNOWN"),
                "audit_status": "completed with limitations" if status_notes else "completed",
                "notes": " ".join(status_notes),
            }
        )
    return rows


def _average_resolution(stats: dict) -> str:
    dimensions = stats.get("dimension_summary", {})
    width = dimensions.get("mean_width")
    height = dimensions.get("mean_height")
    if width is None or height is None:
        return ""
    return f"{width:.1f}x{height:.1f}"


def _source_summary(dataset_name: str, license_info: dict) -> str:
    if dataset_name == "SeaClear Marine Debris Dataset":
        return "SeaClear project / local README identifies ROV field experiments"
    if dataset_name.startswith("NOAA"):
        return "NOAA/NCEI identifiers in local filename or XML metadata"
    if dataset_name == "DRISHTI (external comparator)":
        return "Project documentation references DRISHTI dataset repository"
    if dataset_name == "AI4Shipwrecks":
        return "Dataset folder/archive name; source requires citation verification"
    return "UNKNOWN from inspected local metadata"


def _dhash_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


class DHashTree:
    def __init__(self) -> None:
        self.root: tuple[str, dict[int, Any]] | None = None

    def add(self, value: str, row: dict, threshold: int = 5) -> list[dict]:
        if self.root is None:
            self.root = (value, {"_rows": [row]})
            return []
        matches = []
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = _dhash_distance(value, node[0])
            if distance <= threshold:
                matches.extend(node[1]["_rows"])
            lower = distance - threshold
            upper = distance + threshold
            pending.extend(
                child
                for edge, child in node[1].items()
                if isinstance(edge, int) and lower <= edge <= upper
            )

        node = self.root
        while True:
            distance = _dhash_distance(value, node[0])
            if distance == 0:
                node[1]["_rows"].append(row)
                return matches
            child = node[1].get(distance)
            if child is None:
                node[1][distance] = (value, {"_rows": [row]})
                return matches
            node = child


def _duplicate_report(records: list[dict]) -> dict[str, Any]:
    images = [
        row for row in records
        if row.get("file_type") == "image" and row.get("read_status") == "ok"
        and not _candidate_mask(Path(row["absolute_path"]))
    ]
    sha_groups: dict[str, list[dict]] = defaultdict(list)
    for row in images:
        if row.get("sha256"):
            sha_groups[row["sha256"]].append(row)
    exact_groups = [group for group in sha_groups.values() if len(group) > 1]
    exact_extra = sum(len(group) - 1 for group in exact_groups)

    tree = DHashTree()
    near_pairs = []
    near_pair_count = 0
    for row in images:
        dhash = row.get("dhash")
        if not dhash:
            continue
        matches = tree.add(dhash, row)
        for other in matches:
            if row.get("sha256") == other.get("sha256"):
                continue
            near_pair_count += 1
            if len(near_pairs) < 5000:
                near_pairs.append(
                    {
                        "left": other["relative_path"],
                        "right": row["relative_path"],
                        "left_dataset": other["dataset_name"],
                        "right_dataset": row["dataset_name"],
                        "dhash_hamming_distance": _dhash_distance(dhash, other["dhash"]),
                    }
                )
    return {
        "image_count_in_comparison": len(images),
        "exact_duplicate_group_count": len(exact_groups),
        "exact_duplicate_extra_copy_count": exact_extra,
        "exact_duplicate_image_file_count": sum(len(group) for group in exact_groups),
        "exact_duplicate_groups": [
            {
                "sha256": digest,
                "file_count": len(group),
                "paths": [row["relative_path"] for row in group],
                "datasets": sorted({row["dataset_name"] for row in group}),
            }
            for digest, group in sorted(
                sha_groups.items(), key=lambda item: len(item[1]), reverse=True
            )
            if len(group) > 1
        ],
        "dhash_threshold": 5,
        "suspected_visual_duplicate_pair_count": near_pair_count,
        "suspected_visual_duplicate_pair_sample": near_pairs[:1000],
        "pair_record_cap": 5000,
        "methodology": (
            "Exact duplicates use SHA-256. Suspected visual duplicates use 64-bit "
            "difference hash (dHash), Hamming distance <= 5, with exact-byte "
            "duplicates excluded. Near matches are candidates only; adjacent video "
            "frames and visually similar scenes may be legitimate."
        ),
    }


def _duplicate_markdown(duplicates: dict) -> str:
    lines = [
        "# Dataset duplicate and leakage report",
        "",
        "## Summary",
        "",
        f"- Readable image files compared: {duplicates['image_count_in_comparison']:,}",
        f"- Exact duplicate groups: {duplicates['exact_duplicate_group_count']:,}",
        f"- Exact duplicate extra copies beyond one per group: {duplicates['exact_duplicate_extra_copy_count']:,}",
        f"- Image files participating in exact groups: {duplicates['exact_duplicate_image_file_count']:,}",
        f"- Suspected visual duplicate pairs (dHash distance <= {duplicates['dhash_threshold']}): {duplicates['suspected_visual_duplicate_pair_count']:,}",
        "",
        duplicates["methodology"],
        "",
        "## Exact duplicate groups",
        "",
    ]
    if not duplicates["exact_duplicate_groups"]:
        lines.append("No exact duplicate image groups were found.")
    for group in duplicates["exact_duplicate_groups"][:500]:
        lines.append(f"- SHA-256 `{group['sha256']}` ({group['file_count']} files):")
        lines.extend(f"  - `{path}`" for path in group["paths"])
    lines.extend(["", "## Suspected visual duplicate candidates", ""])
    if not duplicates["suspected_visual_duplicate_pair_sample"]:
        lines.append("No candidates were found at the configured dHash threshold.")
    else:
        lines.append("| Dataset A | Image A | Dataset B | Image B | dHash distance |")
        lines.append("|---|---|---|---|---:|")
        for pair in duplicates["suspected_visual_duplicate_pair_sample"][:1000]:
            lines.append(
                f"| {pair['left_dataset']} | `{pair['left']}` | {pair['right_dataset']} | "
                f"`{pair['right']}` | {pair['dhash_hamming_distance']} |"
            )
    lines.extend(
        [
            "",
            "## Leakage interpretation",
            "",
            "A filename match or dHash match is not proof of train/test leakage. "
            "Review source scene, timestamps, survey mission, and official split "
            "before any merge or split change. No files were merged, moved, or removed.",
            "",
            f"At most {duplicates['pair_record_cap']:,} near-duplicate pairs are retained in the machine-readable output; "
            "the pair count is computed for all matches.",
        ]
    )
    return "\n".join(lines) + "\n"


def _markdown_report(
    generated_at: str,
    datasets_root: Path,
    inventory: list[dict],
    stats: dict[str, Any],
    annotations: dict[str, Any],
    masks: dict[str, Any],
    archives: list[dict],
    noaa: dict,
    duplicates: dict,
    compatibility: list[dict],
    licenses: dict[str, dict],
    errors: list[str],
    durations: dict[str, float],
) -> str:
    ready = sorted({row["algorithm"] for row in compatibility if row["readiness"] == "READY"})
    partial = sorted({row["algorithm"] for row in compatibility if row["readiness"] == "PARTIALLY READY"})
    not_ready = sorted({row["algorithm"] for row in compatibility if row["readiness"] == "NOT READY"})
    totals = {
        "datasets": len(inventory),
        "images": sum(row["image_count"] for row in inventory),
        "annotations": sum(row["annotation_count"] for row in inventory),
        "masks": sum(row["mask_count"] for row in inventory),
        "classes": len(
            {
                f"{row['dataset_name']}:{class_item.split(':', 1)[0]}"
                for row in inventory
                for class_item in row["classes"].split("; ")
                if class_item
            }
        ),
    }
    lines = [
        "# Complete dataset audit report",
        "",
        f"Audit generated: {generated_at}",
        f"Datasets root: `{datasets_root}`",
        "",
        "> This audit is read-only. Source datasets and archives were not modified, moved, renamed, merged, or extracted.",
        "",
        "## 1. Executive summary",
        "",
        f"- Logical dataset components discovered in `datasets/`: **{totals['datasets']}**.",
        f"- Readable extracted image files counted: **{totals['images']:,}**.",
        f"- Annotation instances counted (YOLO boxes/polygons, COCO/VOC objects, LabelMe shapes): **{totals['annotations']:,}**.",
        f"- Annotation files parsed: **{sum(row['annotation_file_count'] for row in inventory):,}**.",
        f"- Candidate pixel-mask files: **{totals['masks']:,}**.",
        f"- Distinct dataset/class combinations observed or configured: **{totals['classes']}**.",
        f"- Exact duplicate extra copies: **{duplicates['exact_duplicate_extra_copy_count']:,}** in {duplicates['exact_duplicate_group_count']:,} groups.",
        f"- Suspected visual duplicate pairs: **{duplicates['suspected_visual_duplicate_pair_count']:,}** at dHash Hamming distance <= {duplicates['dhash_threshold']}.",
        f"- NOAA XYZ status: **{noaa['xyz_status']}**; numeric records: **{noaa['xyz_lines']:,}**; multibeam XML status: **{noaa['xml_status']}**.",
        f"- Audit processing errors/warnings recorded: **{len(errors):,}**.",
        "",
        "Counts are computed from extracted files. Archives are reported separately and are not double-counted as another copy of their extracted images. DRISHTI, located outside `datasets/`, is included only as an external duplicate comparator when available.",
        "",
        "## 2. Dataset inventory",
        "",
        "| Dataset/component | Modality | Images | Annotation instances | Annotation files | Candidate masks | Classes | Formats | License finding |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in inventory:
        lines.append(
            f"| {row['dataset_name']} | {row['modality']} | {row['image_count']} | "
            f"{row['annotation_count']} | {row['annotation_file_count']} | "
            f"{row['mask_count']} | {row['class_count']} | "
            f"{row['image_formats']} | {row['license']} |"
        )
    lines.extend(["", "### Extracted content statistics", ""])
    for dataset_name, dataset_stats in stats.items():
        dims = dataset_stats.get("dimension_summary", {})
        lines.append(f"#### {dataset_name}")
        lines.append("")
        lines.append(
            f"- Images: {dataset_stats['image_count']:,}; unreadable: "
            f"{dataset_stats['corrupted_or_unreadable_count']:,}; pixel decode skipped for "
            f"{dataset_stats['metadata_only_large_count']:,} images above 100 million pixels."
        )
        lines.append(
            f"- Extensions: `{json.dumps(dataset_stats['image_count_by_extension'], ensure_ascii=False)}`."
        )
        lines.append(
            f"- Detected formats: `{json.dumps(dataset_stats['image_count_by_detected_format'], ensure_ascii=False)}`."
        )
        lines.append(
            f"- Modes/channels: `{json.dumps(dataset_stats['image_count_by_mode'], ensure_ascii=False)}` / "
            f"`{json.dumps(dataset_stats['channel_distribution'], ensure_ascii=False)}`."
        )
        lines.append(
            f"- Width range/mean: {dims.get('min_width')}–{dims.get('max_width')} / "
            f"{_format_float(dims.get('mean_width'))}; height range/mean: "
            f"{dims.get('min_height')}–{dims.get('max_height')} / {_format_float(dims.get('mean_height'))}."
        )
        lines.append(
            f"- Mean aspect ratio: {_format_float(dims.get('mean_aspect_ratio'))}; "
            f"file size min/median/max: `{dataset_stats['file_size_summary_bytes']}` bytes."
        )
        resolutions = sorted(
            dataset_stats["resolution_distribution"].items(),
            key=lambda item: item[1],
            reverse=True,
        )[:10]
        lines.append(f"- Most common resolutions: `{json.dumps(dict(resolutions))}`.")
        lines.append("")
    lines.extend(["## 3. Archive inspection and extraction verification", ""])
    if not archives:
        lines.append("No archives were found.")
    for archive in archives:
        lines.append(f"### {archive['filename']} ({archive['archive_type']})")
        lines.append("")
        lines.append(
            f"- Compressed size: {archive.get('compressed_size_bytes')} bytes; member files: "
            f"{archive.get('member_count')}; directories: {archive.get('directory_count')}; "
            f"uncompressed bytes: {archive.get('uncompressed_size_bytes')}."
        )
        lines.append(
            f"- Internal images/annotations/metadata/docs: "
            f"{archive.get('member_images')}/{archive.get('member_annotations')}/"
            f"{archive.get('member_metadata')}/{archive.get('member_documentation')}."
        )
        if archive.get("crc_check_status"):
            lines.append(f"- Full ZIP member read/CRC status: **{archive['crc_check_status']}**.")
        if archive.get("stream_check_status"):
            lines.append(f"- TAR.GZ member stream status: **{archive['stream_check_status']}**.")
        if archive.get("inspection_status"):
            lines.append(f"- Inspection limitation/status: {archive['inspection_status']}.")
        if archive.get("extraction_comparison"):
            lines.append(
                f"- Extracted-content comparison: `{json.dumps(archive['extraction_comparison'], ensure_ascii=False)}`."
            )
        lines.append(f"- Structure sample: `{json.dumps(archive.get('structure_sample', []), ensure_ascii=False)}`.")
        lines.append("")
    lines.extend(["## 4. Annotation, class, and mask audit", ""])
    for dataset_name, ann in annotations.items():
        lines.append(f"### {dataset_name}")
        lines.append("")
        lines.append(
            f"- Annotation formats: `{json.dumps(ann['annotation_formats'], ensure_ascii=False)}`."
        )
        lines.append(
            f"- YOLO instances: {ann['yolo_instance_count']:,} "
            f"(boxes: {ann['yolo_bbox_instance_count']:,}; polygon labels: {ann['yolo_polygon_instance_count']:,}); "
            f"empty label files: {ann['yolo_empty_label_file_count']:,}; malformed lines: "
            f"{ann['yolo_malformed_line_count']:,}; invalid coordinates: {ann['yolo_invalid_coordinate_count']:,}."
        )
        lines.append(
            f"- YOLO observed class counts by ID: `{json.dumps(ann['yolo_instance_count_by_class_id'], ensure_ascii=False)}`; "
            f"configured/observed class names: `{json.dumps(ann['yolo_class_names'], ensure_ascii=False)}`."
        )
        lines.append(
            f"- Readable images with nonempty YOLO labels: {ann['yolo_images_with_nonempty_label_files']:,} / "
            f"{ann['yolo_image_count']:,}."
        )
        for coco in ann.get("coco", []):
            lines.append(
                f"- COCO `{Path(coco['annotation_file']).name}`: {coco['image_count']:,} images, "
                f"{coco['annotation_count']:,} annotations, {len(coco['category_map'])} categories, "
                f"{coco['segmentation_annotation_count']:,} segmentation annotations, "
                f"{coco['missing_image_reference_count']:,} missing image references, "
                f"{coco['invalid_bbox_count']:,} invalid boxes."
            )
        mask = masks.get(dataset_name, {})
        lines.append(
            f"- Candidate masks: {mask.get('candidate_mask_count', 0):,}; pairs by basename stem: "
            f"{mask.get('paired_mask_count_by_matching_stem', 0):,}; unpaired: "
            f"{mask.get('unpaired_mask_count', 0):,}; empty: {mask.get('empty_mask_count', 0):,}; "
            f"binary/two-value: {mask.get('binary_or_two_value_mask_count', 0):,}; "
            f"multi-value: {mask.get('multivalue_mask_count', 0):,}."
        )
        lines.append(
            f"- Pixel values observed across candidate masks: "
            f"`{json.dumps(mask.get('distinct_pixel_values_seen', []))}`."
        )
        lines.append("")
    lines.extend(
        [
            "Mask pairing uses matching filename stems as a candidate check only. It does not prove that the mask is for the same modality, split, or semantic task. In particular, camera segmentation masks must not be treated as sonar masks without direct verification.",
            "",
            "## 5. Dataset-specific findings",
            "",
            "- **SubPipeMini / SubPipeMini2:** directory and config evidence identifies camera streams, high/low-frequency side-scan sonar folders, segmentation-related content where present, and timestamped sensor CSVs including depth, altitude, estimated state, pressure, acceleration, angular velocity, temperature, water velocity, and RPM. The `image` and `timestamp` CSV columns provide synchronization candidates; timestamps/calibration and actual pairs must be validated before fusion or SLAM.",
            "- **SeaClear Marine Debris Dataset:** local README identifies 8,610 ROV camera images, five field locations, 40 categories, and COCO detection/instance-segmentation annotations. The local annotation JSON is parsed independently; the dataset is camera imagery, not sonar.",
            "- **SeaClear2.0:** extracted tree separates `camera_images`, `camera_labels`, `sonar_images`, and `sonar_labels`; label text is parsed as YOLO where structurally valid. Numeric class IDs without a local mapping remain unnamed.",
            "- **AI4Shipwrecks:** official-looking `train`, `test`, and `extras/terrain` layout is preserved. Candidate label images are counted and pixel-inspected; matching stems alone do not prove semantic mask validity. No dataset split was modified.",
            "- **NOAA RB1601:** supplied XYZ sample is parsed as whitespace-separated numeric rows. Column count and numeric ranges are reported without assigning axis meanings or units unless metadata directly documents them.",
            "",
            "## 6. NOAA bathymetry and metadata",
            "",
            f"- XYZ: `{noaa['xyz_file']}`; status `{noaa['xyz_status']}`; numeric rows `{noaa['xyz_lines']:,}`; column counts `{json.dumps(noaa['xyz_column_count_distribution'])}`; non-finite rows `{noaa['xyz_missing_value_rows']:,}`; column ranges `{json.dumps(noaa['xyz_column_ranges'])}`.",
            f"- XML: `{noaa['xml_file']}`; status `{noaa['xml_status']}`; coordinate evidence `{json.dumps(noaa.get('coordinate_reference_evidence', []))}`; CRS interpretation: {noaa.get('crs_interpretation', 'not established')}.",
            f"- Matching line-411 TAR.GZ sidecar: `{json.dumps(noaa.get('xyz_matching_sidecar'), ensure_ascii=False)}`.",
            f"- XYZ coordinate context: `{json.dumps(noaa.get('xyz_coordinate_context'), ensure_ascii=False)}`.",
            "- The matching sidecar supports decimal-degree horizontal coordinates and depth in meters relative to instantaneous sea level. The likely XYZ column order is provisional; confirm its linkage to this exact delivered file and establish survey quality before georeferenced reconstruction.",
            "- The TAR.GZ archive is enumerated and streamed in place; no archive files are extracted to the dataset tree.",
            "",
            "## 7. Exact duplicates and possible leakage",
            "",
            f"- Exact duplicate groups: {duplicates['exact_duplicate_group_count']:,}; excess copies: {duplicates['exact_duplicate_extra_copy_count']:,}.",
            f"- dHash candidate pairs: {duplicates['suspected_visual_duplicate_pair_count']:,} (64-bit dHash, Hamming distance <= {duplicates['dhash_threshold']}).",
            "- Cross-dataset and within-dataset candidate pairs are in `DATASET_DUPLICATES_REPORT.md`. Near duplicates may be adjacent video frames or repeated views and are not automatically leakage.",
            "- DRISHTI is outside `datasets/`; it is included as an external comparator only when its files are present. Results are reported by dataset names/paths; no datasets are merged.",
            "- Mission-, scene-, and timestamp-level split leakage cannot be ruled out from file hashes alone. Use survey/mission identifiers and source metadata when creating splits.",
            "",
            "## 8. Provenance and licensing",
            "",
            "License evidence is extracted only from local READMEs/license/citation documents. UNKNOWN means the local files do not establish dataset-specific terms; it is not permission to redistribute.",
            "",
        ]
    )
    for name, info in licenses.items():
        lines.append(f"- **{name}:** {info.get('license', 'UNKNOWN')}; local documents: `{', '.join(info.get('local_documentation_files', [])) or 'none found'}`.")
    lines.extend(
        [
            "",
            "Check original dataset source pages and publications before redistribution or commercial use. A software repository's code license does not automatically cover downloaded dataset contents.",
            "",
            "## 9. Algorithm compatibility",
            "",
            "| Algorithm | READY | PARTIALLY READY | NOT READY |",
            "|---|---|---|---|",
        ]
    )
    for algorithm in ALGORITHMS:
        states = {
            state: sorted(row["dataset_name"] for row in compatibility if row["algorithm"] == algorithm and row["readiness"] == state)
            for state in ("READY", "PARTIALLY READY", "NOT READY")
        }
        lines.append(
            f"| {algorithm} | {', '.join(states['READY']) or '—'} | "
            f"{', '.join(states['PARTIALLY READY']) or '—'} | {', '.join(states['NOT READY']) or '—'} |"
        )
    lines.extend(["", "The per-dataset details, missing requirements, and recommendations are in `ALGORITHM_COMPATIBILITY_MATRIX.csv`.", ""])
    lines.extend(["## 10. Data quality and recommended preprocessing", ""])
    lines.extend(
        [
            "- Preserve all source data. Work on derived copies for image normalization, grayscale conversion, CLAHE, resizing, tiling, mask conversion, and coordinate transformation.",
            "- Keep camera imagery, side-scan sonar imagery, segmentation masks, object boxes, sensor tables, and NOAA XYZ soundings in modality-specific pipelines. Do not train sonar segmentation from camera masks.",
            "- Verify label/image pairs, class mappings, image dimensions, mask pixel values, and coordinate conventions before model training.",
            "- For sequence data, split by mission, site, line, or source scene. Keep camera-sonar synchronized observations together. Preserve official test splits such as AI4Shipwrecks test.",
            "- Investigate class imbalance using the measured class counts; avoid random frame-level splits for temporally adjacent images.",
            "",
            "## 11. Recommended project architecture",
            "",
            "Maintain a read-only source-data layer, a versioned derived-data/preprocessing layer, dataset-specific parsers and pairing manifests, then model-specific training/evaluation adapters. Keep annotation schema conversions explicit and reversible. Store split definitions by mission/scene. For NOAA, add a validated CRS/unit interpretation step before producing georeferenced surfaces. Keep camera-sonar fusion, segmentation, detection, and current MarineScanAI inference as separate model/data contracts.",
            "",
            "## 12. Missing requirements and next steps",
            "",
            "1. Obtain a local RAR-capable tool to enumerate and CRC-check the SeaClear archive; compare it fully with the extracted tree.",
            "2. Verify dataset-specific licenses, citations, and redistribution terms from original publishers.",
            "3. Confirm SeaClear2.0 class-ID names from source metadata; do not infer them from IDs alone.",
            "4. Visually inspect candidate AI4Shipwrecks/SubPipe mask overlays and confirm modalities/semantics before segmentation training.",
            "5. Confirm SubPipe timestamp relationships, calibration transforms, coordinate frames, units, and sensor quality before fusion, mosaicking, or SLAM.",
            "6. Confirm the NOAA XYZ column order and that the matching line-411 sidecar applies to this exact file before geospatial visualization.",
            "7. Review duplicate candidates with scene metadata and build group-aware splits; do not auto-delete or merge.",
            "",
            "## 13. Audit execution, limitations, and errors",
            "",
            f"- Audit elapsed times by phase: `{json.dumps(durations, sort_keys=True)}` seconds.",
            f"- Processing errors/warnings captured: {len(errors):,}. Full examples are in `DATASET_AUDIT.json` under `audit_errors`.",
            "- Archive ZIP payloads are read fully to validate member CRCs. RAR contents are not inspectable with the tools available at audit time.",
            "- Image statistics are one-image-at-a-time. No original dataset was extracted, renamed, moved, modified, merged, or deleted.",
            "- Visual similarity is a hash-based candidate screen; it does not replace manual review or scene-level provenance.",
            "",
        ]
    )
    if ready:
        lines.append("### Algorithms with at least one READY dataset")
        lines.extend(f"- {name}" for name in ready)
        lines.append("")
    if partial:
        lines.append("### Algorithms with at least one PARTIALLY READY dataset")
        lines.extend(f"- {name}" for name in partial)
        lines.append("")
    if not_ready:
        lines.append("### Algorithms with NOT READY dataset entries")
        lines.extend(f"- {name}" for name in not_ready)
        lines.append("")
    lines.extend(
        [
            "## Generated outputs",
            "",
            "- `DATASET_AUDIT_REPORT.md` — this report.",
            "- `DATASET_INVENTORY.csv` — one row per logical dataset/component.",
            "- `DATASET_AUDIT.json` — structured audit findings.",
            "- `DATASET_FILE_MANIFEST.csv` — physical files, hashes, and image metadata.",
            "- `DATASET_DUPLICATES_REPORT.md` — exact and suspected visual duplicates.",
            "- `ALGORITHM_COMPATIBILITY_MATRIX.csv` — algorithm-by-dataset readiness.",
            "- `DATASET_STRUCTURE.txt` — directory-only tree plus top-level files.",
            "- `AUDIT_README.md` — method, commands, checks, and limitations.",
        ]
    )
    return "\n".join(lines) + "\n"


def _format_float(value: Any) -> str:
    return "unknown" if value is None else f"{float(value):.3f}"


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )


def _write_reports(
    output_root: Path,
    generated_at: str,
    datasets_root: Path,
    project_root: Path,
    dataset_names: list[str],
    records: list[dict],
    stats_by_dataset: dict,
    annotations_by_dataset: dict,
    masks_by_dataset: dict,
    archives: list[dict],
    noaa: dict,
    duplicates: dict,
    compatibility: list[dict],
    inventory: list[dict],
    licenses_by_dataset: dict,
    errors: list[str],
    skipped_links: list[str],
    durations: dict[str, float],
    class_maps: dict,
) -> list[Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    file_manifest = []
    for row in records:
        file_manifest.append(
            {
                "relative_path": row["relative_path"],
                "dataset_name": row["dataset_name"],
                "file_type": row["file_type"],
                "file_extension": row["file_extension"],
                "file_size_bytes": row["file_size_bytes"],
                "sha256": row.get("sha256"),
                "image_width": row.get("image_width"),
                "image_height": row.get("image_height"),
                "image_channels": row.get("image_channels"),
                "read_status": row.get("read_status", "not_applicable"),
                "detected_format": row.get("image_format"),
                "image_mode": row.get("image_mode"),
                "bit_depth": row.get("bit_depth"),
                "crc32": row.get("crc32"),
                "error": row.get("error") or row.get("hash_error"),
            }
        )
    _write_csv(
        output_root / "DATASET_INVENTORY.csv",
        inventory,
        [
            "dataset_name", "source", "modality", "folder_path", "archive_path",
            "image_count", "annotation_count", "annotation_file_count", "mask_count",
            "class_count", "classes", "image_formats", "annotation_formats",
            "average_resolution", "license", "audit_status", "notes",
        ],
    )
    _write_csv(
        output_root / "DATASET_FILE_MANIFEST.csv",
        file_manifest,
        [
            "relative_path", "dataset_name", "file_type", "file_extension",
            "file_size_bytes", "sha256", "image_width", "image_height",
            "image_channels", "read_status", "detected_format", "image_mode",
            "bit_depth", "crc32", "error",
        ],
    )
    _write_csv(
        output_root / "ALGORITHM_COMPATIBILITY_MATRIX.csv",
        compatibility,
        [
            "algorithm", "dataset_name", "readiness", "suitable_datasets",
            "required_input", "available_annotations_or_metadata",
            "training_possible", "missing_requirements", "recommendation",
        ],
    )
    (output_root / "DATASET_DUPLICATES_REPORT.md").write_text(
        _duplicate_markdown(duplicates), encoding="utf-8"
    )
    (output_root / "DATASET_STRUCTURE.txt").write_text(
        _build_tree(datasets_root) + "\n", encoding="utf-8"
    )
    json_payload = {
        "audit_generated_at_utc": generated_at,
        "project_root": str(project_root),
        "datasets_root": str(datasets_root),
        "output_root": str(output_root),
        "read_only": True,
        "dataset_names": dataset_names,
        "dataset_count": len(inventory),
        "totals": {
            "images": sum(row["image_count"] for row in inventory),
            "annotation_instances": sum(row["annotation_count"] for row in inventory),
            "annotation_files": sum(row["annotation_file_count"] for row in inventory),
            "candidate_masks": sum(row["mask_count"] for row in inventory),
            "class_count_by_dataset": {
                row["dataset_name"]: row["class_count"] for row in inventory
            },
        },
        "dataset_inventory": inventory,
        "image_statistics_by_dataset": stats_by_dataset,
        "annotations_by_dataset": annotations_by_dataset,
        "masks_by_dataset": masks_by_dataset,
        "class_maps_from_yaml": class_maps,
        "archives": archives,
        "noaa_rb1601": noaa,
        "duplicates": duplicates,
        "algorithm_compatibility": compatibility,
        "licenses_and_provenance": licenses_by_dataset,
        "audit_errors": errors[:5000],
        "audit_error_count": len(errors),
        "skipped_symlinks": skipped_links[:5000],
        "skipped_symlink_count": len(skipped_links),
        "phase_durations_seconds": durations,
        "image_metadata_note": (
            "Dimensions, mode, channels, format, and bit depth are from Pillow-decoded files. "
            "Image-specific fields are null for non-images."
        ),
    }
    (output_root / "DATASET_AUDIT.json").write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2, default=_jsonable),
        encoding="utf-8",
    )
    report = _markdown_report(
        generated_at,
        datasets_root,
        inventory,
        stats_by_dataset,
        annotations_by_dataset,
        masks_by_dataset,
        archives,
        noaa,
        duplicates,
        compatibility,
        licenses_by_dataset,
        errors,
        durations,
    )
    (output_root / "DATASET_AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    readme = f"""# Dataset audit outputs

Generated at (UTC): {generated_at}

## What was inspected

The audit recursively inventoried regular files below `{datasets_root}` without
following symbolic links. When available, image files under `{DRISHTI_ROOT}`
were added as an external comparator only; they are outside the configured
datasets root. The audit hashed physical files, decoded candidate images one
at a time, parsed recognized annotations and metadata, streamed ZIP/TAR.GZ
members without extracting them, and compared exact and perceptual image hashes.

## Reproduce

From the project root, using the existing virtual environment:

```powershell
.venv\\Scripts\\python.exe scripts\\dataset_audit\\audit_all_datasets.py
```

Optional paths:

```powershell
.venv\\Scripts\\python.exe scripts\\dataset_audit\\audit_all_datasets.py --datasets-root datasets --output-dir dataset_audit_reports
```

The script uses Python standard-library modules plus Pillow and PyYAML when
available. Pillow is required for image inspection. A SQLite cache at
`{output_root / '.audit_cache.sqlite3'}` allows unchanged files to reuse their
SHA-256 and image metadata on reruns. Delete only that cache file if a fresh
recalculation is required; source data is never changed.

## Checks and limitations

- File signature checks and Pillow decoding were attempted for image candidates.
- SHA-256 and CRC32 are computed for physical files; ZIP members are streamed
  for CRC validation and TAR.GZ members are streamed in place.
- ZIP extraction comparison uses normalized member paths, sizes, and CRCs.
- RAR inspection requires an external RAR-compatible parser. If unavailable,
  the script reports that limitation and does not claim archive integrity.
- Candidate visual duplicates use 64-bit dHash with Hamming distance <= 5.
  These are review candidates, not definitive duplicates.
- Mask discovery and stem pairing are heuristic. Human verification is
  required to establish modality and semantic meaning.
- Missing source licenses, CRS definitions, class-name mappings, or sensor
  synchronization information are reported as unknown rather than inferred.

## Outputs

- `DATASET_AUDIT_REPORT.md`
- `DATASET_INVENTORY.csv`
- `DATASET_AUDIT.json`
- `DATASET_FILE_MANIFEST.csv`
- `DATASET_DUPLICATES_REPORT.md`
- `ALGORITHM_COMPATIBILITY_MATRIX.csv`
- `DATASET_STRUCTURE.txt`
- `AUDIT_README.md`

Errors, unsupported formats, and skipped symlinks are retained in the JSON
report. Review the report's limitations before using the findings to plan
training, fusion, or geospatial work.
"""
    (output_root / "AUDIT_README.md").write_text(readme, encoding="utf-8")
    return [
        output_root / name
        for name in (
            "DATASET_AUDIT_REPORT.md",
            "DATASET_INVENTORY.csv",
            "DATASET_AUDIT.json",
            "DATASET_FILE_MANIFEST.csv",
            "DATASET_DUPLICATES_REPORT.md",
            "ALGORITHM_COMPATIBILITY_MATRIX.csv",
            "DATASET_STRUCTURE.txt",
            "AUDIT_README.md",
        )
    ]


def _discover_logical_datasets(records: list[dict]) -> list[str]:
    names = {
        row["dataset_name"]
        for row in records
        if row["dataset_name"] not in {"Unclassified", "External comparator", "DRISHTI (external comparator)"}
    }
    expected_noaa = {
        "NOAA RB1601 bathymetry sample",
        "NOAA RB1601 XML metadata",
        "NOAA RB1601 file-level metadata archive",
    }
    names.update(expected_noaa)
    order = [
        "SubPipeMini",
        "SubPipeMini2",
        "SeaClear Marine Debris Dataset",
        "SeaClear2.0 (sc2_marseilles_udod)",
        "AI4Shipwrecks",
        "NOAA RB1601 bathymetry sample",
        "NOAA RB1601 XML metadata",
        "NOAA RB1601 file-level metadata archive",
    ]
    return [name for name in order if name in names] + sorted(names.difference(order))


def run_audit(datasets_root: Path, output_root: Path, project_root: Path) -> list[Path]:
    started = time.monotonic()
    generated_at = datetime.now(timezone.utc).isoformat()
    output_root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(output_root / "audit.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    durations: dict[str, float] = {}
    errors: list[str] = []
    root_files, skipped_links = _walk_files(datasets_root)
    if not datasets_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {datasets_root}")

    comparator_files: list[Path] = []
    if DRISHTI_ROOT.is_dir():
        all_drishti, drishti_links = _walk_files(DRISHTI_ROOT)
        comparator_files = [
            path for path in all_drishti
            if path.suffix.casefold() in IMAGE_SUFFIXES
            or (
                path.suffix.casefold() == ".txt"
                and any(part.casefold() in {"labels", "label"} for part in path.parts)
            )
        ]
        skipped_links.extend(drishti_links)
    files = sorted(set(root_files + comparator_files), key=lambda path: str(path).casefold())
    logging.info(
        "Discovered %d physical files under datasets and %d external DRISHTI comparator files",
        len(root_files),
        len(comparator_files),
    )

    cache = AuditCache(output_root / ".audit_cache.sqlite3")
    phase = time.monotonic()
    try:
        records, file_errors = _audit_physical_files(
            files, datasets_root, project_root, output_root, cache
        )
        errors.extend(file_errors)
        durations["filesystem_and_image_inventory"] = time.monotonic() - phase
        cache.commit()

        dataset_names = _discover_logical_datasets(records)
        records_by_dataset: dict[str, list[dict]] = defaultdict(list)
        for row in records:
            records_by_dataset[row["dataset_name"]].append(row)
        class_maps = _load_class_maps(records, datasets_root)

        phase = time.monotonic()
        stats_by_dataset = {
            name: _image_statistics(records_by_dataset.get(name, []))
            for name in dataset_names
        }
        durations["image_statistics"] = time.monotonic() - phase

        phase = time.monotonic()
        annotations_by_dataset = {
            name: _annotation_statistics(
                records_by_dataset.get(name, []), class_maps.get(name, {})
            )
            for name in dataset_names
        }
        masks_by_dataset = {
            name: _mask_statistics(records_by_dataset.get(name, []))
            for name in dataset_names
        }
        durations["annotation_and_mask_audit"] = time.monotonic() - phase

        phase = time.monotonic()
        archive_paths = [
            Path(row["absolute_path"])
            for row in records
            if row.get("file_type") == "archive"
        ]
        archives = _inspect_archives(archive_paths, records, datasets_root)
        durations["archive_inspection"] = time.monotonic() - phase
        for archive in archives:
            if archive.get("crc_check_status") in {"failed", "unreadable"}:
                errors.append(
                    f"Archive {archive['filename']} CRC inspection: "
                    f"{archive.get('crc_error') or archive.get('crc_error_examples')}"
                )

        phase = time.monotonic()
        noaa = _parse_noaa(records, datasets_root, archives)
        durations["noaa_inspection"] = time.monotonic() - phase

        phase = time.monotonic()
        duplicates = _duplicate_report(records)
        durations["duplicate_analysis"] = time.monotonic() - phase

        phase = time.monotonic()
        licenses_by_dataset = {
            name: _license_summary(records_by_dataset.get(name, []))
            for name in dataset_names
        }
        # Local project documentation establishes the DRISHTI dataset source/license
        # as a reference only; it is not treated as an in-scope extracted dataset.
        if comparator_files:
            licenses_by_dataset["DRISHTI (external comparator)"] = {
                "license": "CC-BY-SA-4.0 stated by project documentation; verify against current original dataset card",
                "license_evidence": [
                    {
                        "file": "README.md",
                        "matched_text": "DRISHTI dataset card states CC-BY-SA-4.0",
                        "context": "External comparator only; not counted in datasets/ inventory.",
                    }
                ],
                "local_documentation_files": ["README.md"],
                "warning": "Source license should be rechecked against the publisher's dataset card.",
            }
        flags_by_dataset = {}
        compatibility = []
        for name in dataset_names:
            flags = _dataset_flags(
                name,
                records_by_dataset.get(name, []),
                annotations_by_dataset.get(name, {}),
                masks_by_dataset.get(name, {}),
                noaa,
            )
            flags_by_dataset[name] = flags
            compatibility.extend(_compatibility_for_dataset(name, flags))
        if comparator_files:
            name = "DRISHTI (external comparator)"
            records_for = records_by_dataset.get(name, [])
            ann = _annotation_statistics(records_for, class_maps.get(name, {}))
            mask = _mask_statistics(records_for)
            flags = _dataset_flags(name, records_for, ann, mask, noaa)
            compatibility.extend(_compatibility_for_dataset(name, flags))
        durations["compatibility_and_provenance"] = time.monotonic() - phase

        phase = time.monotonic()
        inventory = _dataset_inventory(
            dataset_names,
            records_by_dataset,
            stats_by_dataset,
            annotations_by_dataset,
            masks_by_dataset,
            licenses_by_dataset,
            archives,
        )
        durations["report_generation_prep"] = time.monotonic() - phase
        durations["total_before_report_generation"] = time.monotonic() - started
        report_paths = _write_reports(
            output_root,
            generated_at,
            datasets_root,
            project_root,
            dataset_names,
            records,
            stats_by_dataset,
            annotations_by_dataset,
            masks_by_dataset,
            archives,
            noaa,
            duplicates,
            compatibility,
            inventory,
            licenses_by_dataset,
            errors,
            skipped_links,
            durations,
            class_maps,
        )
        logging.info("Generated %d report files", len(report_paths))
        return report_paths
    finally:
        cache.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only audit of all datasets under the project datasets directory."
    )
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=DEFAULT_DATASETS_ROOT,
        help="Dataset root to audit (default: project datasets/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory for generated reports and resumable cache.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root used for relative manifest paths.",
    )
    args = parser.parse_args()
    try:
        outputs = run_audit(
            args.datasets_root.resolve(),
            args.output_dir.resolve(),
            args.project_root.resolve(),
        )
    except Exception:
        logging.exception("Dataset audit failed before reports were completed.")
        raise
    print("\nAudit report locations:")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
