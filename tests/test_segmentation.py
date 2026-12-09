from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.models.unet import UNet
from src.evaluate_unet import evaluate_test_split
from src.segmentation import (
    AI4ShipwrecksTileDataset,
    binary_mask_metrics,
    discover_image_mask_pairs,
    load_segmentation_checkpoint,
    predict_foreground_scores,
    segmentation_overlay,
    validate_ai4shipwrecks_dataset,
)
from src import train_unet


def _write_pair(
    root: Path,
    split: str,
    name: str,
    image: np.ndarray,
    mask: np.ndarray,
) -> None:
    image_dir = root / split / "images"
    mask_dir = root / split / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(image_dir / f"{name}.png")
    Image.fromarray(mask).save(mask_dir / f"{name}.png")


class SegmentationTests(unittest.TestCase):
    def test_unet_preserves_odd_spatial_dimensions(self) -> None:
        model = UNet(base_channels=2).eval()
        with torch.inference_mode():
            output = model(torch.zeros(1, 1, 31, 43))
        self.assertEqual(tuple(output.shape), (1, 1, 31, 43))

    def test_dataset_pairs_and_returns_fixed_size_grayscale_tiles(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image = np.full((48, 64), 100, dtype=np.uint8)
            mask = np.zeros((48, 64), dtype=np.uint8)
            mask[17:23, 31:39] = 1
            _write_pair(root, "train", "sample", image, mask)

            dataset = AI4ShipwrecksTileDataset(
                root,
                split="train",
                tile_size=32,
                training=True,
                seed=1,
            )
            input_tile, mask_tile = dataset[0]

            self.assertEqual(len(dataset), 1)
            self.assertEqual(tuple(input_tile.shape), (1, 32, 32))
            self.assertEqual(tuple(mask_tile.shape), (1, 32, 32))
            self.assertAlmostEqual(float(input_tile.max()), 100 / 255)
            self.assertTrue(torch.isin(mask_tile, torch.tensor([0.0, 1.0])).all())
            self.assertTrue(discover_image_mask_pairs(root, "train"))

    def test_pair_validation_rejects_unpaired_images_and_nonbinary_masks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_dir = root / "train" / "images"
            mask_dir = root / "train" / "labels"
            image_dir.mkdir(parents=True)
            mask_dir.mkdir(parents=True)
            Image.new("L", (32, 32)).save(image_dir / "missing_mask.png")
            with self.assertRaisesRegex(ValueError, "without masks"):
                discover_image_mask_pairs(root, "train")

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[5:10, 5:10] = 255
            _write_pair(
                root,
                "train",
                "invalid_mask",
                np.zeros((32, 32), dtype=np.uint8),
                mask,
            )
            with self.assertRaisesRegex(ValueError, "only 0 and 1"):
                discover_image_mask_pairs(root, "train")

    def test_pair_validation_rejects_dimension_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _write_pair(
                root,
                "train",
                "wrong_size",
                np.zeros((32, 32), dtype=np.uint8),
                np.zeros((31, 32), dtype=np.uint8),
            )
            with self.assertRaisesRegex(ValueError, "dimensions do not match"):
                discover_image_mask_pairs(root, "train")

    def test_training_dataset_excludes_small_images_and_rejects_test_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            _write_pair(
                root,
                "train",
                "small",
                np.zeros((24, 64), dtype=np.uint8),
                np.zeros((24, 64), dtype=np.uint8),
            )
            _write_pair(
                root,
                "train",
                "large",
                np.zeros((64, 64), dtype=np.uint8),
                np.zeros((64, 64), dtype=np.uint8),
            )
            _write_pair(
                root,
                "test",
                "held_out",
                np.zeros((64, 64), dtype=np.uint8),
                np.zeros((64, 64), dtype=np.uint8),
            )

            dataset = AI4ShipwrecksTileDataset(
                root,
                split="train",
                tile_size=32,
            )

            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset.excluded_undersized, ["small.png"])
            with self.assertRaisesRegex(ValueError, "official train split"):
                AI4ShipwrecksTileDataset(root, split="test", tile_size=32)

    def test_validation_report_keeps_extras_separate_and_checks_split_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image = np.zeros((32, 32), dtype=np.uint8)
            mask = np.zeros((32, 32), dtype=np.uint8)
            _write_pair(root, "train", "train_sample", image, mask)
            _write_pair(root, "test", "test_sample", image, mask)
            _write_pair(root, "extras/terrain", "terrain_sample", image, mask)

            report = validate_ai4shipwrecks_dataset(root)

            self.assertEqual(report["splits"]["train"]["image_count"], 1)
            self.assertEqual(report["splits"]["test"]["image_count"], 1)
            self.assertEqual(report["splits"]["extras/terrain"]["empty_mask_count"], 1)
            self.assertEqual(
                report["validation"]["identical_train_test_image_hashes"],
                1,
            )

    def test_sliding_inference_returns_full_resolution_scores(self) -> None:
        model = UNet(base_channels=2).eval()
        image = Image.fromarray(np.full((35, 51), 120, dtype=np.uint8))

        scores = predict_foreground_scores(
            model,
            image,
            tile_size=32,
            overlap=8,
            batch_size=2,
        )

        self.assertEqual(scores.shape, (35, 51))
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())
        integer_array_scores = predict_foreground_scores(
            model,
            np.full((32, 32), 100, dtype=np.int64),
            tile_size=32,
            overlap=8,
        )
        self.assertEqual(integer_array_scores.shape, (32, 32))

    def test_checkpoint_round_trip_and_metrics_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "unet.pth"
            model = UNet(base_channels=2)
            torch.save(
                {
                    "architecture": "ai4shipwrecks_unet_binary_v1",
                    "model_state": model.state_dict(),
                    "metadata": {"base_channels": 2, "tile_size": 32},
                },
                checkpoint_path,
            )

            loaded, metadata = load_segmentation_checkpoint(checkpoint_path)

            self.assertEqual(metadata["tile_size"], 32)
            self.assertEqual(loaded.training, False)

        empty_metrics = binary_mask_metrics(
            np.zeros((2, 2), dtype=bool),
            np.zeros((2, 2), dtype=bool),
        )
        self.assertEqual(empty_metrics["dice"], 1.0)
        self.assertEqual(empty_metrics["iou"], 1.0)
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            binary_mask_metrics(np.zeros((2, 2)), np.zeros((3, 3)))

    def test_training_and_held_out_evaluation_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image = np.full((64, 64), 100, dtype=np.uint8)
            mask = np.zeros((64, 64), dtype=np.uint8)
            mask[24:40, 24:40] = 1
            _write_pair(root, "train", "training_sample", image, mask)
            _write_pair(root, "test", "held_out_sample", image, mask)
            _write_pair(
                root,
                "test",
                "held_out_empty",
                image,
                np.zeros((64, 64), dtype=np.uint8),
            )
            checkpoint = root / "models" / "unet.pth"
            arguments = [
                "train_unet",
                "--dataset-root",
                str(root),
                "--output",
                str(checkpoint),
                "--epochs",
                "1",
                "--batch-size",
                "1",
                "--tile-size",
                "32",
                "--base-channels",
                "2",
                "--device",
                "cpu",
            ]

            with patch("sys.argv", arguments):
                train_unet.main()
            report = evaluate_test_split(
                root,
                checkpoint,
                device="cpu",
            )

            self.assertTrue(checkpoint.is_file())
            self.assertEqual(report["images_evaluated"], 2)
            self.assertEqual(report["split"], "test")
            self.assertEqual(report["ground_truth_empty_masks"], 1)
            self.assertEqual(report["ground_truth_masks_with_foreground"], 1)
            self.assertIn("dice", report["metrics"])

    def test_overlay_requires_matching_dimensions(self) -> None:
        image = Image.new("RGB", (10, 8))
        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            segmentation_overlay(image, np.zeros((8, 9), dtype=bool))


if __name__ == "__main__":
    unittest.main()
