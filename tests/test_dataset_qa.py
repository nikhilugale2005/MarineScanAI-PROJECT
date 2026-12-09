import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.segmentation import validate_ai4shipwrecks_dataset


class DatasetValidationTests(unittest.TestCase):
    def test_validator_reports_paired_splits_and_no_cross_split_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for split, filename, pixel_value in (
                ("train", "training", 100),
                ("test", "held_out", 101),
            ):
                image_dir = root / split / "images"
                mask_dir = root / split / "labels"
                image_dir.mkdir(parents=True)
                mask_dir.mkdir(parents=True)
                Image.fromarray(
                    np.full((32, 48), pixel_value, dtype=np.uint8)
                ).save(
                    image_dir / f"{filename}.png"
                )
                Image.fromarray(np.zeros((32, 48), dtype=np.uint8)).save(
                    mask_dir / f"{filename}.png"
                )

            report = validate_ai4shipwrecks_dataset(root)

            self.assertTrue(report["validation"]["image_mask_pairs_match"])
            self.assertEqual(report["splits"]["train"]["paired_count"], 1)
            self.assertEqual(report["splits"]["test"]["empty_mask_count"], 1)
            self.assertEqual(
                report["validation"]["identical_train_test_image_hashes"],
                0,
            )

    def test_validator_rejects_missing_official_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaisesRegex(FileNotFoundError, "images and labels"):
                validate_ai4shipwrecks_dataset(root)


if __name__ == "__main__":
    unittest.main()
