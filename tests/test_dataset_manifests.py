from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image
import numpy as np

from src.dataset_manifests import build_drishti_manifest

from src.dataset_manifests import clamp_yolo_box, seaclear_supergroup


class DatasetManifestTests(unittest.TestCase):
    def test_drishti_manifest_reports_pairing_stem_hash_and_label_issues(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for split in ("train", "val", "test"):
                (root / split / "images").mkdir(parents=True)
                (root / split / "labels").mkdir(parents=True)

            for split in ("train", "val", "test"):
                image = root / split / "images" / "shared.png"
                label = root / split / "labels" / "shared.txt"
                Image.fromarray(np.full((32, 32), 100, dtype=np.uint8)).save(image)
                label.write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            report = build_drishti_manifest(root)

            self.assertEqual(report["stem_overlaps"]["all_three"]["count"], 1)
            self.assertEqual(len(report["exact_hash_cross_split"]), 1)
            self.assertEqual(report["splits"]["train"]["instance_count"], 1)
            self.assertEqual(report["splits"]["train"]["class_instance_counts"]["shipwreck"], 1)
            self.assertEqual(report["leakage_status"], "NEEDS_INVESTIGATION")

    def test_clamp_yolo_box_handles_valid_edge_rounding_and_invalid(self) -> None:
        box, status = clamp_yolo_box(0.5, 0.5, 0.2, 0.2)
        self.assertEqual(status, "valid")
        self.assertEqual(box, (0.5, 0.5, 0.2, 0.2))

        clamped, status = clamp_yolo_box(0.842422, 0.622917, 0.315156, 0.754167)
        self.assertEqual(status, "clamped_edge")
        self.assertIsNotNone(clamped)
        cx, cy, w, h = clamped
        self.assertGreaterEqual(cx - w / 2, 0.0)
        self.assertLessEqual(cx + w / 2, 1.0)
        self.assertGreaterEqual(cy - h / 2, 0.0)
        self.assertLessEqual(cy + h / 2, 1.0)

        zero_w, status = clamp_yolo_box(0.0, 0.167008, 0.0, 0.079918)
        self.assertEqual(status, "invalid")
        self.assertIsNone(zero_w)

        far_oob, status = clamp_yolo_box(1.5, 0.5, 0.2, 0.2)
        self.assertEqual(status, "invalid")
        self.assertIsNone(far_oob)

    def test_seaclear_supergroup_mapping(self) -> None:
        self.assertEqual(seaclear_supergroup("bottle_plastic"), "debris")
        self.assertEqual(seaclear_supergroup("animal_fish"), "animal")
        self.assertEqual(seaclear_supergroup("plant"), "plant")
        self.assertEqual(seaclear_supergroup("rov_bluerov"), "rov")
        self.assertEqual(seaclear_supergroup("unknown_instance"), "unknown")


if __name__ == "__main__":
    unittest.main()
