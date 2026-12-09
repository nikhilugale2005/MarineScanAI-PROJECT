from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.sonar_processing import (
    apply_clahe_to_sonar,
    load_subpipe_state_records,
    match_sonar_timestamp_with_status,
    match_sonar_timestamp_to_state,
    summarize_subpipe_trajectory,
)


class SonarProcessingTests(unittest.TestCase):
    def test_timestamp_match_status_is_explicit_for_invalid_and_missing_data(self) -> None:
        result = match_sonar_timestamp_with_status(
            "not-a-timestamp",
            [{"timestamp": 100.0}],
        )
        self.assertFalse(result["matched"])
        self.assertEqual(result["reason"], "invalid_timestamp")

        result = match_sonar_timestamp_with_status("100.5", [])
        self.assertFalse(result["matched"])
        self.assertEqual(result["reason"], "no_state_records")

        result = match_sonar_timestamp_with_status(
            "100.5",
            [{"timestamp": 100.25, "x_m": 1.0}],
            max_delta_seconds=0.5,
        )
        self.assertTrue(result["matched"])
        self.assertEqual(result["reason"], "matched")

        result = match_sonar_timestamp_with_status(
            "100.5",
            [{"timestamp": 102.0, "x_m": 1.0}],
            max_delta_seconds=0.25,
        )
        self.assertFalse(result["matched"])
        self.assertEqual(result["reason"], "outside_tolerance")

    def test_apply_clahe_preserves_shape_and_original(self) -> None:
        source = Image.new("RGB", (64, 64), color=(80, 80, 80))
        arr = np.asarray(source).copy()
        arr[16:48, 16:48] = 120
        img = Image.fromarray(arr)
        enhanced = apply_clahe_to_sonar(img)
        self.assertEqual(enhanced.shape, (64, 64))
        self.assertEqual(enhanced.dtype, np.uint8)
        self.assertGreater(int(enhanced.max()) - int(enhanced.min()), 40)

    def test_subpipe_sensor_loading_and_timestamp_match_if_present(self) -> None:
        csv_path = Path("datasets/SubPipeMini/SubPipeMini/DATA/EstimatedState.csv")
        if not csv_path.is_file():
            self.skipTest("SubPipeMini EstimatedState.csv not present locally.")
        records = load_subpipe_state_records(csv_path)
        self.assertGreater(len(records), 1000)
        summary = summarize_subpipe_trajectory(records)
        self.assertGreater(summary["path_length_m"], 0.0)
        matched = match_sonar_timestamp_to_state("1693573934.93", records, max_delta_seconds=1.0)
        self.assertIsNotNone(matched)
        self.assertLessEqual(matched["time_delta_seconds"], 1.0)


if __name__ == "__main__":
    unittest.main()
