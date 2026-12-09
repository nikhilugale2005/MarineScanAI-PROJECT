"""SeaClear Marine Debris camera-modality data loaders and derived YOLO converter.

Strictly separated from sonar pipelines. Reads the Phase 1 location-disjoint
manifest (``seaclear_location_splits.json``) and COCO ``dataset.json`` without
modifying source datasets.
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import ROOT_DIR
from src.dataset_manifests import seaclear_supergroup

SEACLEAR_ROOT = ROOT_DIR / "datasets" / "Seaclear Marine Debris Dataset"
SEACLEAR_SPLITS_MANIFEST = (
    ROOT_DIR / "dataset_audit_reports" / "manifests" / "seaclear_location_splits.json"
)
DERIVED_SEACLEAR_YOLO_ROOT = ROOT_DIR / "datasets_derived" / "seaclear_camera_yolo"

CAMERA_CLASSIFIER_CLASSES = ("debris", "animal", "plant", "rov")
CAMERA_CLASSIFIER_TO_ID = {name: idx for idx, name in enumerate(CAMERA_CLASSIFIER_CLASSES)}

# Semantic segmentation labels for DeepLabV3+ (255 = ignore unknown_instance)
CAMERA_SEG_CLASSES = ("background", "debris", "animal", "plant", "rov")
CAMERA_SEG_TO_ID = {name: idx for idx, name in enumerate(CAMERA_SEG_CLASSES)}
SEG_IGNORE_INDEX = 255


def load_seaclear_index(
    *,
    seaclear_root: Path = SEACLEAR_ROOT,
    manifest_path: Path = SEACLEAR_SPLITS_MANIFEST,
) -> tuple[dict[str, list[dict[str, Any]]], dict[int, dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Load split metadata, category lookup, and COCO annotations grouped by image_id."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"SeaClear split manifest not found: {manifest_path}")
    coco_path = seaclear_root / "dataset.json"
    if not coco_path.is_file():
        raise FileNotFoundError(f"SeaClear dataset.json not found: {coco_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    categories = {
        int(cat["id"]): {
            "id": int(cat["id"]),
            "name": str(cat["name"]),
            "supergroup": seaclear_supergroup(str(cat["name"])),
        }
        for cat in coco.get("categories", [])
    }
    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    return manifest["splits"], categories, anns_by_image


def crop_box_bounds(
    bbox: list[float],
    image_width: int,
    image_height: int,
    *,
    pad_fraction: float = 0.12,
    min_size: int = 8,
) -> tuple[int, int, int, int] | None:
    """Convert COCO ``[x, y, w, h]`` to clamped padded ``(x1, y1, x2, y2)`` crop coordinates."""
    if len(bbox) < 4:
        return None
    x, y, w, h = (float(v) for v in bbox[:4])
    if w <= 0 or h <= 0:
        return None
    pad_x = w * pad_fraction
    pad_y = h * pad_fraction
    x1 = max(0, int(math_floor(x - pad_x)))
    y1 = max(0, int(math_floor(y - pad_y)))
    x2 = min(image_width, int(math_ceil(x + w + pad_x)))
    y2 = min(image_height, int(math_ceil(y + h + pad_y)))
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return x1, y1, x2, y2


def math_floor(v: float) -> float:
    return float(np.floor(v))


def math_ceil(v: float) -> float:
    return float(np.ceil(v))


def rasterize_seaclear_mask(
    annotations: list[dict[str, Any]],
    categories: dict[int, dict[str, Any]],
    src_size: tuple[int, int],
    target_size: tuple[int, int],
) -> np.ndarray:
    """Rasterize COCO polygon segmentations into a ``(H, W)`` class-ID mask."""
    src_w, src_h = src_size
    dst_h, dst_w = target_size
    scale_x = dst_w / float(src_w)
    scale_y = dst_h / float(src_h)
    mask = np.zeros((dst_h, dst_w), dtype=np.uint8)

    # Sort larger areas first so smaller foreground objects stay visible inside overlaps
    ordered = sorted(annotations, key=lambda ann: float(ann.get("area") or 0.0), reverse=True)
    for ann in ordered:
        cat_info = categories.get(int(ann["category_id"]))
        if cat_info is None:
            continue
        supergroup = cat_info["supergroup"]
        label_id = SEG_IGNORE_INDEX if supergroup == "unknown" else CAMERA_SEG_TO_ID[supergroup]
        seg = ann.get("segmentation")
        if not isinstance(seg, list):
            continue
        for poly in seg:
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= scale_x
            pts[:, 1] *= scale_y
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], int(label_id))
    return mask


class SeaClearCropDataset(Dataset[tuple[torch.Tensor, int]]):
    """Padded object crops from SeaClear COCO boxes for camera classification."""

    def __init__(
        self,
        split: str,
        *,
        image_size: int = 128,
        max_samples: int | None = None,
        seaclear_root: Path = SEACLEAR_ROOT,
        manifest_path: Path = SEACLEAR_SPLITS_MANIFEST,
        seed: int = 42,
    ) -> None:
        splits, categories, anns_by_image = load_seaclear_index(
            seaclear_root=seaclear_root,
            manifest_path=manifest_path,
        )
        if split not in splits:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(splits)}.")

        self.seaclear_root = seaclear_root
        samples: list[dict[str, Any]] = []
        for entry in splits[split]:
            rel_path = entry["relative_path"]
            w, h = int(entry["width"]), int(entry["height"])
            for ann in anns_by_image.get(int(entry["image_id"]), []):
                cat = categories.get(int(ann["category_id"]))
                if cat is None or cat["supergroup"] not in CAMERA_CLASSIFIER_TO_ID:
                    continue
                bounds = crop_box_bounds(ann["bbox"], w, h)
                if bounds is None:
                    continue
                samples.append(
                    {
                        "path": seaclear_root / rel_path,
                        "bounds": bounds,
                        "label": CAMERA_CLASSIFIER_TO_ID[cat["supergroup"]],
                    }
                )

        if max_samples is not None and len(samples) > max_samples:
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(samples), size=max_samples, replace=False)
            samples = [samples[int(i)] for i in sorted(indices)]

        self.samples = samples
        self.class_counts = Counter(item["label"] for item in samples)
        self._to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )
        # Preload resized 128x128 RGB uint8 crops grouped by source image so each
        # 1920x1080 JPEG is decoded at most once instead of once per crop per epoch.
        self._cached_crops: list[tuple[np.ndarray, int]] | None = None
        if len(samples) <= 8000:
            by_path: dict[Path, list[tuple[int, tuple[int, int, int, int], int]]] = {}
            for idx, item in enumerate(samples):
                by_path.setdefault(item["path"], []).append(
                    (idx, item["bounds"], int(item["label"]))
                )
            cached: list[tuple[np.ndarray, int] | None] = [None] * len(samples)
            for path, group in by_path.items():
                with Image.open(path) as img:
                    rgb = img.convert("RGB")
                    for idx, bounds, label in group:
                        resized = rgb.crop(bounds).resize(
                            (image_size, image_size),
                            Image.Resampling.BILINEAR,
                        )
                        cached[idx] = (np.asarray(resized, dtype=np.uint8), label)
            self._cached_crops = [item for item in cached if item is not None]
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if self._cached_crops is not None:
            arr, label = self._cached_crops[index]
            return self._to_tensor(Image.fromarray(arr)), label
        sample = self.samples[index]
        with Image.open(sample["path"]) as img:
            crop = img.convert("RGB").crop(sample["bounds"]).resize(
                (self.image_size, self.image_size),
                Image.Resampling.BILINEAR,
            )
            return self._to_tensor(crop), int(sample["label"])


class SeaClearSegmentationDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Aspect-preserving RGB frames and semantic masks for camera DeepLabV3+."""

    def __init__(
        self,
        split: str,
        *,
        target_size: tuple[int, int] = (288, 512),
        max_images: int | None = None,
        seaclear_root: Path = SEACLEAR_ROOT,
        manifest_path: Path = SEACLEAR_SPLITS_MANIFEST,
        seed: int = 42,
    ) -> None:
        splits, categories, anns_by_image = load_seaclear_index(
            seaclear_root=seaclear_root,
            manifest_path=manifest_path,
        )
        if split not in splits:
            raise ValueError(f"Unknown split {split!r}.")

        entries = list(splits[split])
        if max_images is not None and len(entries) > max_images:
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(entries), size=max_images, replace=False)
            entries = [entries[int(i)] for i in sorted(indices)]

        self.seaclear_root = seaclear_root
        self.entries = entries
        self.categories = categories
        self.anns_by_image = anns_by_image
        self.target_size = target_size
        self._to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )
        self._cached_frames: list[tuple[np.ndarray, np.ndarray]] | None = None
        if len(entries) <= 800:
            dst_h, dst_w = target_size
            cached_list: list[tuple[np.ndarray, np.ndarray]] = []
            for entry in entries:
                path = self.seaclear_root / entry["relative_path"]
                with Image.open(path) as img:
                    resized = img.convert("RGB").resize((dst_w, dst_h), Image.Resampling.BILINEAR)
                    arr = np.asarray(resized, dtype=np.uint8)
                anns = self.anns_by_image.get(int(entry["image_id"]), [])
                mask = rasterize_seaclear_mask(
                    anns,
                    self.categories,
                    (int(entry["width"]), int(entry["height"])),
                    self.target_size,
                )
                cached_list.append((arr, mask))
            self._cached_frames = cached_list

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cached_frames is not None:
            arr, mask = self._cached_frames[index]
            return self._to_tensor(Image.fromarray(arr)), torch.from_numpy(mask.astype(np.int64))
        entry = self.entries[index]
        path = self.seaclear_root / entry["relative_path"]
        dst_h, dst_w = self.target_size
        with Image.open(path) as img:
            resized = img.convert("RGB").resize((dst_w, dst_h), Image.Resampling.BILINEAR)
            image_tensor = self._to_tensor(resized)
        anns = self.anns_by_image.get(int(entry["image_id"]), [])
        mask = rasterize_seaclear_mask(
            anns,
            self.categories,
            (int(entry["width"]), int(entry["height"])),
            self.target_size,
        )
        return image_tensor, torch.from_numpy(mask.astype(np.int64))


def prepare_seaclear_yolo_dataset(
    output_root: Path = DERIVED_SEACLEAR_YOLO_ROOT,
    *,
    seaclear_root: Path = SEACLEAR_ROOT,
    manifest_path: Path = SEACLEAR_SPLITS_MANIFEST,
    use_supergroups: bool = False,
) -> Path:
    """Create derived YOLO detection labels & dataset YAML without altering raw SeaClear files."""
    if output_root.exists() and any(output_root.iterdir()):
        yaml_path = output_root / "seaclear_camera.yaml"
        if yaml_path.is_file():
            return yaml_path
        raise FileExistsError(f"Refusing to populate non-empty directory: {output_root}")

    splits, categories, anns_by_image = load_seaclear_index(
        seaclear_root=seaclear_root,
        manifest_path=manifest_path,
    )
    if use_supergroups:
        class_names = ["debris", "animal", "plant", "rov", "unknown"]
        name_to_yolo_id = {name: idx for idx, name in enumerate(class_names)}
    else:
        ordered_cats = sorted(categories.values(), key=lambda c: c["id"])
        class_names = [cat["name"] for cat in ordered_cats]
        cat_id_to_yolo_id = {cat["id"]: idx for idx, cat in enumerate(ordered_cats)}

    output_root.mkdir(parents=True, exist_ok=True)
    for split, entries in splits.items():
        img_dir = output_root / split / "images"
        lbl_dir = output_root / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for entry in entries:
            src_img = seaclear_root / entry["relative_path"]
            stem = f"{entry['site']}_{entry['image_id']}"
            dst_img = img_dir / f"{stem}{src_img.suffix.lower()}"
            if not dst_img.exists():
                shutil.copyfile(src_img, dst_img)

            iw = float(entry["width"])
            ih = float(entry["height"])
            lines: list[str] = []
            for ann in anns_by_image.get(int(entry["image_id"]), []):
                x, y, w, h = (float(v) for v in ann["bbox"][:4])
                if w <= 0 or h <= 0:
                    continue
                x1 = max(0.0, min(iw, x))
                y1 = max(0.0, min(ih, y))
                x2 = max(0.0, min(iw, x + w))
                y2 = max(0.0, min(ih, y + h))
                nw = (x2 - x1) / iw
                nh = (y2 - y1) / ih
                if nw <= 0.0 or nh <= 0.0:
                    continue
                cx = ((x1 + x2) / 2.0) / iw
                cy = ((y1 + y2) / 2.0) / ih
                if use_supergroups:
                    cat = categories.get(int(ann["category_id"]))
                    cls_id = name_to_yolo_id[cat["supergroup"]] if cat else name_to_yolo_id["unknown"]
                else:
                    cls_id = cat_id_to_yolo_id[int(ann["category_id"])]
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    yaml_lines = [
        f"path: {output_root.resolve()}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        "",
        "names:",
    ]
    for idx, name in enumerate(class_names):
        yaml_lines.append(f"  {idx}: {name}")

    yaml_path = output_root / "seaclear_camera.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return yaml_path
