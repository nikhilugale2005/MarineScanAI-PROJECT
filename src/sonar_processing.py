"""Sonar preprocessing (CLAHE enhancement) and SubPipe sensor/navigation helpers."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def apply_clahe_to_sonar(
    image: Image.Image | np.ndarray,
    *,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast on a sonar image copy via CLAHE without altering originals."""
    if not math.isfinite(clip_limit) or clip_limit <= 0:
        raise ValueError("clip_limit must be finite and positive.")
    if len(tile_grid_size) != 2 or min(tile_grid_size) < 1:
        raise ValueError("tile_grid_size must be a pair of positive integers.")

    if isinstance(image, Image.Image):
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    else:
        arr = np.asarray(image)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = arr[:, :, :3].astype(np.uint8)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            gray = arr[:, :, 0].astype(np.uint8)
        elif arr.ndim == 2:
            gray = arr.astype(np.uint8)
        else:
            raise ValueError("Input must be a 2-D grayscale or 3-D RGB/RGBA image.")

    if gray.size == 0:
        raise ValueError("Cannot apply CLAHE to an empty image.")

    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def load_subpipe_state_records(estimated_state_csv: Path) -> list[dict[str, Any]]:
    """Parse SubPipe ``EstimatedState.csv`` navigation rows with clean typed fields."""
    if not estimated_state_csv.is_file():
        raise FileNotFoundError(f"EstimatedState.csv not found: {estimated_state_csv}")

    records: list[dict[str, Any]] = []
    with estimated_state_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cleaned = {k.strip(): (v or "").strip() for k, v in row.items() if k is not None}
            image_ref = cleaned.get("image", "")
            timestamp_str = cleaned.get("timestamp", "")
            if not timestamp_str:
                continue
            try:
                ts = float(timestamp_str)
                x_m = float(cleaned["x (m)"])
                y_m = float(cleaned["y (m)"])
                z_m = float(cleaned["z (m)"])
                depth_m = float(cleaned["depth (m)"])
                alt_m = float(cleaned["alt (m)"])
            except (KeyError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (ts, x_m, y_m, z_m, depth_m, alt_m)):
                continue
            records.append(
                {
                    "image_stem": Path(image_ref).stem if image_ref else "",
                    "timestamp": ts,
                    "x_m": x_m,
                    "y_m": y_m,
                    "z_m": z_m,
                    "depth_m": depth_m,
                    "alt_m": alt_m,
                }
            )
    records.sort(key=lambda item: item["timestamp"])
    return records


def match_sonar_timestamp_to_state(
    sonar_stem: str,
    state_records: list[dict[str, Any]],
    *,
    max_delta_seconds: float = 1.0,
) -> dict[str, Any] | None:
    """Match a SubPipe sonar frame timestamp to the nearest AUV navigation state."""
    if not state_records:
        return None
    try:
        target_ts = float(sonar_stem)
    except ValueError:
        return None
    if not math.isfinite(target_ts):
        return None

    best = min(state_records, key=lambda rec: abs(rec["timestamp"] - target_ts))
    delta = abs(best["timestamp"] - target_ts)
    if delta > max_delta_seconds:
        return None
    return {**best, "time_delta_seconds": delta}


def match_sonar_timestamp_with_status(
    sonar_stem: str,
    state_records: list[dict[str, Any]],
    *,
    max_delta_seconds: float = 1.0,
) -> dict[str, Any]:
    """Return either a state match or an explicit synchronization failure."""
    if max_delta_seconds < 0:
        return {
            "matched": False,
            "reason": "invalid_tolerance",
            "state": None,
            "input_stem": sonar_stem,
        }
    if not state_records:
        return {
            "matched": False,
            "reason": "no_state_records",
            "state": None,
            "input_stem": sonar_stem,
        }
    try:
        target_ts = float(sonar_stem)
    except (TypeError, ValueError):
        return {
            "matched": False,
            "reason": "invalid_timestamp",
            "state": None,
            "input_stem": sonar_stem,
        }
    if not math.isfinite(target_ts):
        return {
            "matched": False,
            "reason": "invalid_timestamp",
            "state": None,
            "input_stem": sonar_stem,
        }
    best = min(state_records, key=lambda rec: abs(rec["timestamp"] - target_ts))
    delta = abs(best["timestamp"] - target_ts)
    if delta > max_delta_seconds:
        return {
            "matched": False,
            "reason": "outside_tolerance",
            "state": None,
            "input_stem": sonar_stem,
            "nearest_delta_seconds": delta,
        }
    return {
        "matched": True,
        "reason": "matched",
        "state": {**best, "time_delta_seconds": delta},
        "input_stem": sonar_stem,
        "nearest_delta_seconds": delta,
    }


def summarize_subpipe_trajectory(state_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize AUV path length, depth/altitude bounds, and robust kinematic outliers."""
    if not state_records:
        raise ValueError("Cannot summarize an empty SubPipe state sequence.")

    xs = np.array([r["x_m"] for r in state_records], dtype=np.float64)
    ys = np.array([r["y_m"] for r in state_records], dtype=np.float64)
    depths = np.array([r["depth_m"] for r in state_records], dtype=np.float64)
    alts = np.array([r["alt_m"] for r in state_records], dtype=np.float64)
    timestamps = np.array([r["timestamp"] for r in state_records], dtype=np.float64)

    step_dist = np.hypot(np.diff(xs), np.diff(ys))
    path_length_m = float(step_dist.sum()) if step_dist.size else 0.0
    duration_s = float(timestamps[-1] - timestamps[0])

    # Median Absolute Deviation (MAD) z-score across altitude & depth jumps
    features = np.column_stack((depths, alts))
    med = np.median(features, axis=0)
    mad = np.median(np.abs(features - med), axis=0)
    safe_mad = np.where(mad > 1e-6, mad * 1.4826, 1.0)
    robust_z = np.max(np.abs((features - med) / safe_mad), axis=1)
    outlier_count = int(np.count_nonzero(robust_z > 3.5))

    return {
        "record_count": len(state_records),
        "duration_seconds": duration_s,
        "path_length_m": path_length_m,
        "depth_range_m": (float(depths.min()), float(depths.max())),
        "altitude_range_m": (float(alts.min()), float(alts.max())),
        "robust_z_outlier_count": outlier_count,
    }
