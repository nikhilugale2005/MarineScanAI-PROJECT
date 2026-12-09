from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.camera_data import (
    CAMERA_SEG_TO_ID,
    SEG_IGNORE_INDEX,
    SEACLEAR_ROOT,
    SEACLEAR_SPLITS_MANIFEST,
    SeaClearCropDataset,
    SeaClearSegmentationDataset,
    crop_box_bounds,
    rasterize_seaclear_mask,
)


class CameraDataTests(unittest.TestCase):
    def test_crop_box_bounds_and_mask_rasterization(self) -> None:
        bounds = crop_box_bounds([10, 20, 40, 30], 200, 200)
        self.assertIsNotNone(bounds)
        x1, y1, x2, y2 = bounds
        self.assertGreater(x2, x1)
        self.assertGreater(y2, y1)
        self.assertIsNone(crop_box_bounds([10, 20, 2, 2], 200, 200))

        anns = [
            {
                "category_id": 1,
                "area": 1000,
                "segmentation": [[20, 20, 120, 20, 120, 120, 20, 120]],
            },
            {
                "category_id": 2,
                "area": 200,
                "segmentation": [[40, 40, 80, 40, 80, 80, 40, 80]],
            },
        ]
        cats = {
            1: {"id": 1, "name": "bottle_plastic", "supergroup": "debris"},
            2: {"id": 2, "name": "unknown_instance", "supergroup": "unknown"},
        }
        mask = rasterize_seaclear_mask(anns, cats, (200, 200), (100, 100))
        self.assertEqual(mask.shape, (100, 100))
        self.assertEqual(int(mask[15, 15]), CAMERA_SEG_TO_ID["debris"])
        self.assertEqual(int(mask[30, 30]), SEG_IGNORE_INDEX)
        self.assertEqual(int(mask[0, 0]), CAMERA_SEG_TO_ID["background"])

    def test_seaclear_datasets_load_real_samples_if_present(self) -> None:
        if not SEACLEAR_ROOT.is_dir() or not SEACLEAR_SPLITS_MANIFEST.is_file():
            self.skipTest("SeaClear dataset or split manifest not present.")
        crop_ds = SeaClearCropDataset("val", max_samples=8)
        self.assertEqual(len(crop_ds), 8)
        tensor, label = crop_ds[0]
        self.assertEqual(tuple(tensor.shape), (3, 128, 128))
        self.assertIn(label, range(4))

        seg_ds = SeaClearSegmentationDataset("val", max_images=4)
        self.assertEqual(len(seg_ds), 4)
        img_t, mask_t = seg_ds[0]
        self.assertEqual(tuple(img_t.shape), (3, 288, 512))
        self.assertEqual(tuple(mask_t.shape), (288, 512))
        self.assertTrue(np.issubdtype(mask_t.numpy().dtype, np.integer))


if __name__ == "__main__":
    unittest.main()
