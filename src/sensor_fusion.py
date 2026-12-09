"""Multimodal camera-sonar pairing, SubPipe HF/LF matching, and Isolation Forest scoring."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.dataset_manifests import SEACLEAR2_DIR, SUBPIPE1_DATA_DIR, SUBPIPE2_DATA_DIR, clamp_yolo_box
from src.sonar_processing import load_subpipe_state_records, match_sonar_timestamp_to_state


def load_seaclear2_paired_observations(
    seaclear2_root: Path = SEACLEAR2_DIR,
) -> list[dict[str, Any]]:
    """Return all paired camera-sonar observation stems with cleaned YOLO annotations."""
    cam_img_dir = seaclear2_root / "camera_images"
    son_img_dir = seaclear2_root / "sonar_images"
    cam_lbl_dir = seaclear2_root / "camera_labels"
    son_lbl_dir = seaclear2_root / "sonar_labels"
    if not cam_img_dir.is_dir() or not son_img_dir.is_dir():
        return []

    cam_imgs = {p.stem: p for p in sorted(cam_img_dir.iterdir()) if p.is_file()}
    son_imgs = {p.stem: p for p in sorted(son_img_dir.iterdir()) if p.is_file()}
    paired_stems = sorted(set(cam_imgs) & set(son_imgs))

    def read_boxes(lbl_path: Path) -> list[dict[str, Any]]:
        if not lbl_path.is_file():
            return []
        boxes: list[dict[str, Any]] = []
        for raw in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = raw.split()
            if len(parts) != 5:
                continue
            cleaned, _ = clamp_yolo_box(*(float(v) for v in parts[1:]))
            if cleaned is None:
                continue
            boxes.append(
                {
                    "class_id": parts[0],
                    "cx": cleaned[0],
                    "cy": cleaned[1],
                    "w": cleaned[2],
                    "h": cleaned[3],
                }
            )
        return boxes

    observations: list[dict[str, Any]] = []
    for stem in paired_stems:
        cam_boxes = read_boxes(cam_lbl_dir / f"{stem}.txt")
        son_boxes = read_boxes(son_lbl_dir / f"{stem}.txt")
        cam_count = len(cam_boxes)
        son_count = len(son_boxes)
        if cam_count > 0 and son_count > 0:
            agreement = "Both sensors detect objects"
        elif cam_count > 0 or son_count > 0:
            agreement = "Single-sensor detection (complementary evidence)"
        else:
            agreement = "Both sensors empty"
        observations.append(
            {
                "observation_id": stem,
                "camera_path": cam_imgs[stem],
                "sonar_path": son_imgs[stem],
                "camera_boxes": cam_boxes,
                "sonar_boxes": son_boxes,
                "camera_count": cam_count,
                "sonar_count": son_count,
                "agreement": agreement,
            }
        )
    return observations


def find_subpipe_hf_lf_pairs(
    data_dir: Path,
    *,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Pair SubPipe high-frequency (900 kHz) and low-frequency (455 kHz) sonar frames with navigation state."""
    hf_dir = data_dir / "SSS_HF_images" / "Image"
    lf_dir = data_dir / "SSS_LF_images" / "Image"
    if not hf_dir.is_dir() or not lf_dir.is_dir():
        return []

    hf_map = {p.stem: p for p in sorted(hf_dir.iterdir()) if p.is_file()}
    lf_map = {p.stem: p for p in sorted(lf_dir.iterdir()) if p.is_file()}
    common_stems = sorted(set(hf_map) & set(lf_map))[:limit]

    state_csv = data_dir / "EstimatedState.csv"
    states = load_subpipe_state_records(state_csv) if state_csv.is_file() else []

    pairs: list[dict[str, Any]] = []
    for stem in common_stems:
        matched_state = (
            match_sonar_timestamp_to_state(stem, states, max_delta_seconds=1.5)
            if states
            else None
        )
        pairs.append(
            {
                "timestamp_stem": stem,
                "hf_path": hf_map[stem],
                "lf_path": lf_map[stem],
                "state": matched_state,
            }
        )
    return pairs


@dataclass
class _IsolationNode:
    feature_idx: int | None = None
    split_val: float = 0.0
    left: "_IsolationNode | None" = None
    right: "_IsolationNode | None" = None
    size: int = 0


def _c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    euler = 0.5772156649
    return 2.0 * (math.log(n - 1) + euler) - (2.0 * (n - 1) / n)


class SimpleIsolationForest:
    """Lightweight NumPy Isolation Forest for numeric feature & embedding anomaly scoring."""

    def __init__(
        self,
        *,
        n_trees: int = 64,
        sample_size: int = 128,
        seed: int = 42,
    ) -> None:
        if n_trees < 1 or sample_size < 4:
            raise ValueError("n_trees must be >= 1 and sample_size >= 4.")
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.seed = seed
        self._trees: list[_IsolationNode] = []
        self._train_sample_size = sample_size
        self._n_features: int | None = None

    def _build_tree(
        self,
        x: np.ndarray,
        depth: int,
        max_depth: int,
        rng: np.random.Generator,
    ) -> _IsolationNode:
        n_samples, n_features = x.shape
        if depth >= max_depth or n_samples <= 1:
            return _IsolationNode(size=n_samples)

        feat_order = rng.permutation(n_features)
        for feat in feat_order:
            col = x[:, feat]
            lo = float(col.min())
            hi = float(col.max())
            if hi - lo <= 1e-12:
                continue
            split = float(rng.uniform(lo, hi))
            left_mask = col < split
            if np.all(left_mask) or not np.any(left_mask):
                continue
            return _IsolationNode(
                feature_idx=int(feat),
                split_val=split,
                left=self._build_tree(x[left_mask], depth + 1, max_depth, rng),
                right=self._build_tree(x[~left_mask], depth + 1, max_depth, rng),
                size=n_samples,
            )
        return _IsolationNode(size=n_samples)

    def fit(self, features: np.ndarray) -> "SimpleIsolationForest":
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] < 1:
            raise ValueError("features must be a 2-D array with at least 4 samples.")
        if not np.isfinite(arr).all():
            raise ValueError("features contain non-finite values.")

        rng = np.random.default_rng(self.seed)
        sub_n = min(self.sample_size, arr.shape[0])
        self._train_sample_size = sub_n
        self._n_features = arr.shape[1]
        max_depth = max(1, int(math.ceil(math.log2(sub_n))))
        self._trees = []
        for _ in range(self.n_trees):
            idx = rng.choice(arr.shape[0], size=sub_n, replace=False)
            self._trees.append(self._build_tree(arr[idx], 0, max_depth, rng))
        return self

    def _path_length(self, row: np.ndarray, node: _IsolationNode, depth: int) -> float:
        if node.feature_idx is None:
            return float(depth) + _c_factor(node.size)
        if row[node.feature_idx] < node.split_val:
            assert node.left is not None
            return self._path_length(row, node.left, depth + 1)
        assert node.right is not None
        return self._path_length(row, node.right, depth + 1)

    def anomaly_scores(self, features: np.ndarray) -> np.ndarray:
        """Return bounded anomaly scores in ``[0, 1]`` (closer to 1 = more unusual)."""
        if not self._trees or self._n_features is None:
            raise RuntimeError("SimpleIsolationForest must be fitted before scoring.")
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != self._n_features:
            raise ValueError(
                f"Expected 2-D array with {self._n_features} features, got shape {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("features contain non-finite values.")
        denom = max(1e-9, _c_factor(self._train_sample_size))
        scores = np.empty(arr.shape[0], dtype=np.float64)
        for i, row in enumerate(arr):
            mean_path = float(
                np.mean([self._path_length(row, tree, 0) for tree in self._trees])
            )
            scores[i] = math.pow(2.0, -mean_path / denom)
        return scores
