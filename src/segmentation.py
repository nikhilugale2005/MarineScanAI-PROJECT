from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.models.unet import UNet


IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"})
SEGMENTATION_ARCHITECTURE = "ai4shipwrecks_unet_binary_v1"
VALID_SPLITS = frozenset({"train", "test", "extras/terrain"})


@dataclass(frozen=True)
class ImageMaskPair:
    image_path: Path
    mask_path: Path


def _indexed_files(directory: Path) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in sorted(directory.iterdir(), key=lambda item: item.name.casefold()):
        if not path.is_file() or path.suffix.casefold() not in IMAGE_SUFFIXES:
            continue
        key = path.stem.casefold()
        if key in indexed:
            raise ValueError(f"Duplicate image stem {path.stem!r} in {directory}.")
        indexed[key] = path
    return indexed


def _read_mask(mask_path: Path) -> np.ndarray:
    try:
        with Image.open(mask_path) as mask_image:
            mask = np.asarray(mask_image)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read segmentation mask: {mask_path}") from exc
    if mask.ndim != 2:
        raise ValueError(f"Segmentation mask must be single-channel: {mask_path}")
    if mask.size == 0 or int(mask.min()) < 0 or int(mask.max()) > 1:
        raise ValueError(
            f"Segmentation mask must contain only 0 and 1 pixel values: {mask_path}"
        )
    return mask


def discover_image_mask_pairs(dataset_root: Path, split: str) -> list[ImageMaskPair]:
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported AI4Shipwrecks split: {split!r}")

    split_root = dataset_root / split
    image_dir = split_root / "images"
    mask_dir = split_root / "labels"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Expected both images and labels directories under {split_root}."
        )

    images = _indexed_files(image_dir)
    masks = _indexed_files(mask_dir)
    missing_masks = sorted(images.keys() - masks.keys())
    missing_images = sorted(masks.keys() - images.keys())
    if missing_masks or missing_images:
        details = []
        if missing_masks:
            details.append(f"images without masks: {missing_masks[:5]}")
        if missing_images:
            details.append(f"masks without images: {missing_images[:5]}")
        raise ValueError(f"Unpaired AI4Shipwrecks data in {split_root}: {'; '.join(details)}")

    pairs = []
    for key in sorted(images):
        image_path = images[key]
        mask_path = masks[key]
        try:
            with Image.open(image_path) as image:
                image_size = image.size
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not read sonar image: {image_path}") from exc
        mask = _read_mask(mask_path)
        if image_size != (mask.shape[1], mask.shape[0]):
            raise ValueError(
                f"Image and mask dimensions do not match for {image_path.name}: "
                f"{image_size} vs {(mask.shape[1], mask.shape[0])}."
            )
        pairs.append(ImageMaskPair(image_path=image_path, mask_path=mask_path))
    return pairs


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_summary(pairs: list[ImageMaskPair]) -> dict[str, Any]:
    positive_pixels = 0
    total_pixels = 0
    empty_masks = 0
    dimensions: Counter[str] = Counter()
    undersized_images = []
    for pair in pairs:
        mask = _read_mask(pair.mask_path)
        count = int(mask.sum())
        positive_pixels += count
        total_pixels += int(mask.size)
        empty_masks += count == 0
        dimensions[f"{mask.shape[1]}x{mask.shape[0]}"] += 1
        if min(mask.shape) < 256:
            undersized_images.append(
                {
                    "image": pair.image_path.name,
                    "width": int(mask.shape[1]),
                    "height": int(mask.shape[0]),
                    "empty_mask": count == 0,
                }
            )
    return {
        "image_count": len(pairs),
        "paired_count": len(pairs),
        "unpaired_image_count": 0,
        "unpaired_mask_count": 0,
        "empty_mask_count": empty_masks,
        "foreground_mask_count": len(pairs) - empty_masks,
        "positive_pixels": positive_pixels,
        "total_pixels": total_pixels,
        "foreground_pixel_fraction": (
            positive_pixels / total_pixels if total_pixels else 0.0
        ),
        "dimensions": dict(sorted(dimensions.items())),
        "default_tile_size": 256,
        "undersized_for_default_tile_count": len(undersized_images),
        "undersized_for_default_tile_images": undersized_images,
        "mask_values": [0, 1],
    }


def validate_ai4shipwrecks_dataset(dataset_root: Path) -> dict[str, Any]:
    split_pairs: dict[str, list[ImageMaskPair]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for split in ("train", "test", "extras/terrain"):
        split_root = dataset_root / split
        if not split_root.is_dir() and split == "extras/terrain":
            continue
        pairs = discover_image_mask_pairs(dataset_root, split)
        split_pairs[split] = pairs
        summaries[split] = _split_summary(pairs)

    train_hashes = {
        _file_sha256(pair.image_path): pair.image_path.name
        for pair in split_pairs["train"]
    }
    test_hashes = {
        _file_sha256(pair.image_path): pair.image_path.name
        for pair in split_pairs["test"]
    }
    duplicate_hashes = sorted(train_hashes.keys() & test_hashes.keys())
    train_stems = {pair.image_path.stem.casefold() for pair in split_pairs["train"]}
    test_stems = {pair.image_path.stem.casefold() for pair in split_pairs["test"]}
    return {
        "schema_version": 1,
        "dataset": "AI4Shipwrecks",
        "dataset_root": str(dataset_root),
        "validation": {
            "image_mask_pairs_match": True,
            "mask_values_are_binary_zero_one": True,
            "paired_dimensions_match": True,
            "identical_train_test_image_hashes": len(duplicate_hashes),
            "train_test_stem_overlap": len(train_stems & test_stems),
        },
        "splits": summaries,
        "limitations": [
            "The local dataset has no README, citation, or license file; redistribution rights remain unverified.",
            "Visual review was limited to a small sample of overlays and is not exhaustive mask adjudication.",
            "The extras/terrain masks are empty and are reported separately from the train/test splits.",
        ],
    }


class AI4ShipwrecksTileDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """One random, mask-aware crop per source image and epoch."""

    def __init__(
        self,
        dataset_root: Path,
        *,
        split: str = "train",
        tile_size: int = 256,
        training: bool = True,
        seed: int = 42,
    ) -> None:
        if tile_size < 32 or tile_size % 16:
            raise ValueError("tile_size must be at least 32 and divisible by 16.")
        if training and split != "train":
            raise ValueError("Training samples must come from the official train split.")
        pairs = discover_image_mask_pairs(dataset_root, split)
        self.excluded_undersized: list[str] = []
        if training:
            eligible_pairs = []
            for pair in pairs:
                with Image.open(pair.image_path) as image:
                    if min(image.size) < tile_size:
                        self.excluded_undersized.append(pair.image_path.name)
                        continue
                eligible_pairs.append(pair)
            pairs = eligible_pairs
        self.pairs = pairs
        if not self.pairs:
            raise ValueError(
                f"No training images at least {tile_size} pixels high and wide were found "
                f"in {dataset_root / split}."
            )
        self.tile_size = tile_size
        self.training = training
        self._random = random.Random(seed)

    def __len__(self) -> int:
        return len(self.pairs)

    def _crop_origin(
        self,
        width: int,
        height: int,
        mask: Image.Image,
    ) -> tuple[int, int]:
        max_top = max(0, height - self.tile_size)
        max_left = max(0, width - self.tile_size)
        if not self.training:
            return max_top // 2, max_left // 2

        use_foreground = mask.getbbox() is not None and self._random.random() < 0.5
        if use_foreground:
            scale = max(1, math.ceil(max(width, height) / 2048))
            sample_size = (
                max(1, math.ceil(width / scale)),
                max(1, math.ceil(height / scale)),
            )
            if mask.mode == "P":
                sample = mask.resize(sample_size, Image.Resampling.NEAREST)
            else:
                sample = (
                    mask.convert("L")
                    .point(lambda value: 255 if value else 0)
                    .resize(sample_size, Image.Resampling.BOX)
                )
            foreground = np.argwhere(np.asarray(sample) > 0)
            if foreground.size:
                row, column = self._random.choice(foreground.tolist())
                y = min(height - 1, int((row + 0.5) * height / sample_size[1]))
                x = min(width - 1, int((column + 0.5) * width / sample_size[0]))
                top = max(0, min(max_top, y - self.tile_size // 2))
                left = max(0, min(max_left, x - self.tile_size // 2))
                return top, left
        return (
            self._random.randint(0, max_top) if max_top else 0,
            self._random.randint(0, max_left) if max_left else 0,
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self.pairs[index]
        with Image.open(pair.mask_path) as mask_file:
            width, height = mask_file.size
            top, left = self._crop_origin(width, height, mask_file)
            box = (
                left,
                top,
                min(width, left + self.tile_size),
                min(height, top + self.tile_size),
            )
            mask_tile = np.asarray(mask_file.crop(box), dtype=np.uint8)
        with Image.open(pair.image_path) as image_file:
            if image_file.size != (width, height):
                raise ValueError(f"Image and mask dimensions changed for {pair.image_path.name}.")
            image_tile = np.asarray(
                image_file.crop(box).convert("L"),
                dtype=np.uint8,
            )
        pad_height = max(0, self.tile_size - image_tile.shape[0])
        pad_width = max(0, self.tile_size - image_tile.shape[1])
        if pad_height or pad_width:
            image_tile = np.pad(
                image_tile,
                ((0, pad_height), (0, pad_width)),
                mode="edge",
            )
            mask_tile = np.pad(
                mask_tile,
                ((0, pad_height), (0, pad_width)),
                mode="constant",
                constant_values=0,
            )
        image_tile = image_tile.astype(np.float32) / 255.0
        mask_tile = mask_tile.astype(np.float32)
        return (
            torch.from_numpy(image_tile[None, ...]),
            torch.from_numpy(mask_tile[None, ...]),
        )


def _window_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def _uint8_pixels(array: np.ndarray) -> np.ndarray:
    if array.size == 0 or not np.issubdtype(array.dtype, np.number):
        raise ValueError("Input image must contain numeric pixel values.")
    if not np.isfinite(array).all():
        raise ValueError("Input image contains non-finite pixel values.")
    if float(array.min()) < 0:
        raise ValueError("Input image must not contain negative pixel values.")
    if np.issubdtype(array.dtype, np.integer):
        maximum = float(array.max())
        if maximum <= 255:
            return array.astype(np.uint8)
        dtype_maximum = float(np.iinfo(array.dtype).max)
        scale = 255.0 / (dtype_maximum if array.dtype.kind == "u" else maximum)
        return np.clip(array.astype(np.float32) * scale, 0, 255).astype(np.uint8)

    values = array.astype(np.float32)
    if float(values.max()) <= 1:
        values *= 255.0
    return np.clip(values, 0, 255).round().astype(np.uint8)


def _grayscale_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    else:
        array = np.asarray(image)
        if array.ndim == 3:
            if array.shape[2] == 1:
                array = array[:, :, 0]
            elif array.shape[2] >= 3:
                rgb = _uint8_pixels(array[:, :, :3])
                array = np.asarray(Image.fromarray(rgb).convert("L"))
            else:
                raise ValueError("Input image must be grayscale, RGB, or RGBA.")
        if array.ndim != 2:
            raise ValueError("Input image must be a numeric two-dimensional image.")
        gray = _uint8_pixels(array)
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError("Input image is empty or has an invalid shape.")
    return gray


def predict_foreground_scores(
    model: UNet,
    image: Image.Image | np.ndarray,
    *,
    device: torch.device | str = "cpu",
    tile_size: int = 256,
    overlap: int = 64,
    batch_size: int = 8,
) -> np.ndarray:
    if tile_size < 16 or tile_size % 16:
        raise ValueError("tile_size must be at least 16 and divisible by 16.")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must be non-negative and smaller than tile_size.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    gray = _grayscale_array(image)
    height, width = gray.shape
    stride = tile_size - overlap
    y_starts = _window_starts(height, tile_size, stride)
    x_starts = _window_starts(width, tile_size, stride)
    padded = np.pad(
        gray,
        ((0, max(0, tile_size - height)), (0, max(0, tile_size - width))),
        mode="edge",
    )
    locations = [(top, left) for top in y_starts for left in x_starts]
    scores = np.zeros((height, width), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.uint32)
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(locations), batch_size):
            batch_locations = locations[offset : offset + batch_size]
            tiles = np.stack(
                [
                    padded[top : top + tile_size, left : left + tile_size]
                    for top, left in batch_locations
                ]
            ).astype(np.float32)
            tensor = torch.from_numpy(tiles[:, None, ...] / 255.0).to(device)
            logits = model(tensor)
            if logits.shape != tensor.shape:
                raise ValueError(
                    "Segmentation model output must match the input tile dimensions."
                )
            batch_scores = torch.sigmoid(logits).cpu().numpy()[:, 0]
            for (top, left), tile_scores in zip(batch_locations, batch_scores):
                valid_height = min(tile_size, height - top)
                valid_width = min(tile_size, width - left)
                scores[
                    top : top + valid_height,
                    left : left + valid_width,
                ] += tile_scores[:valid_height, :valid_width]
                counts[
                    top : top + valid_height,
                    left : left + valid_width,
                ] += 1
    if np.any(counts == 0):
        raise RuntimeError("Sliding-window inference left uncovered image pixels.")
    return scores / counts


def binary_mask_metrics(
    predicted_mask: np.ndarray,
    target_mask: np.ndarray,
) -> dict[str, float | int]:
    predicted = np.asarray(predicted_mask, dtype=bool)
    target = np.asarray(target_mask, dtype=bool)
    if predicted.shape != target.shape:
        raise ValueError("Predicted and target masks must have matching shapes.")
    true_positive = int(np.count_nonzero(predicted & target))
    false_positive = int(np.count_nonzero(predicted & ~target))
    false_negative = int(np.count_nonzero(~predicted & target))
    union = true_positive + false_positive + false_negative
    dice_denominator = 2 * true_positive + false_positive + false_negative
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 1.0
        ),
        "recall": (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 1.0
        ),
        "dice": (
            2 * true_positive / dice_denominator if dice_denominator else 1.0
        ),
        "iou": true_positive / union if union else 1.0,
    }


def load_segmentation_checkpoint(
    checkpoint_path: Path,
    device: torch.device | str = "cpu",
) -> tuple[UNet, dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Segmentation checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(
            str(checkpoint_path),
            map_location=device,
            weights_only=True,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Could not read segmentation checkpoint: {checkpoint_path}") from exc
    if not isinstance(payload, dict) or payload.get("architecture") != SEGMENTATION_ARCHITECTURE:
        raise ValueError(f"Unsupported segmentation checkpoint format: {checkpoint_path}")
    state = payload.get("model_state")
    metadata = payload.get("metadata")
    if not isinstance(state, dict) or not isinstance(metadata, dict):
        raise ValueError(f"Segmentation checkpoint is missing model metadata: {checkpoint_path}")
    base_channels = metadata.get("base_channels")
    if isinstance(base_channels, bool) or not isinstance(base_channels, int) or base_channels < 1:
        raise ValueError("Segmentation checkpoint has an invalid base_channels value.")
    tile_size = metadata.get("tile_size")
    if (
        isinstance(tile_size, bool)
        or not isinstance(tile_size, int)
        or tile_size < 32
        or tile_size % 16
    ):
        raise ValueError("Segmentation checkpoint has an invalid tile_size value.")
    model = UNet(base_channels=base_channels).to(device)
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise ValueError(
            f"Segmentation checkpoint does not match the model architecture: {checkpoint_path}"
        ) from exc
    model.eval()
    return model, metadata


def load_segmentation_model(
    checkpoint_path: Path,
    device: torch.device | str = "cpu",
) -> UNet:
    model, _ = load_segmentation_checkpoint(checkpoint_path, device)
    return model


def segmentation_overlay(
    image: Image.Image,
    foreground_mask: np.ndarray,
) -> Image.Image:
    mask = np.asarray(foreground_mask, dtype=bool)
    if mask.shape != (image.height, image.width):
        raise ValueError("Foreground mask and source image dimensions must match.")
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (25, 197, 216, 0))
    alpha = np.where(mask, 128, 0).astype(np.uint8)
    overlay.putalpha(Image.fromarray(alpha))
    return Image.alpha_composite(base, overlay).convert("RGB")


def sha256_file(path: Path) -> str:
    return _file_sha256(path)
