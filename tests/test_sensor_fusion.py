from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.sensor_fusion import (
    SimpleIsolationForest,
    find_subpipe_hf_lf_pairs,
    load_seaclear2_paired_observations,
)


class SensorFusionTests(unittest.TestCase):
    def test_isolation_forest_flags_injected_outlier(self) -> None:
        rng = np.random.default_rng(7)
        normal = rng.normal(loc=0.0, scale=0.4, size=(120, 4))
        outlier = np.array([[5.5, -6.0, 4.8, 5.2]])
        forest = SimpleIsolationForest(n_trees=48, sample_size=64, seed=42).fit(normal)
        normal_scores = forest.anomaly_scores(normal[:10])
        outlier_score = float(forest.anomaly_scores(outlier)[0])
        self.assertGreater(outlier_score, float(normal_scores.mean()) + 0.15)
        self.assertTrue(0.0 <= outlier_score <= 1.0)

        with self.assertRaisesRegex(ValueError, "non-finite"):
            forest.anomaly_scores(np.array([[np.nan, 0.0, 0.0, 0.0]]))
        with self.assertRaisesRegex(ValueError, "4 features"):
            forest.anomaly_scores(np.array([[0.0, 0.0]]))

    def test_seaclear2_and_subpipe_pairs_if_present(self) -> None:
        sc2_obs = load_seaclear2_paired_observations()
        if sc2_obs:
            self.assertEqual(len(sc2_obs), 491)
            self.assertIn("agreement", sc2_obs[0])

        sp1_dir = Path("datasets/SubPipeMini/SubPipeMini/DATA")
        if sp1_dir.is_dir():
            pairs = find_subpipe_hf_lf_pairs(sp1_dir, limit=10)
            self.assertEqual(len(pairs), 10)
            self.assertIsNotNone(pairs[0]["state"])


if __name__ == "__main__":
    unittest.main()
