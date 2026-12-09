from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image
from torch import nn

from src.inference import (
    exceeds_threshold,
    load_autoencoder_model,
    load_threshold,
    load_uploaded_image,
    load_yolo_model,
    preprocess_autoencoder_image,
    preprocess_image,
    reconstruct,
)
from src.config import AUTOENCODER_CHECKPOINT_PATH, ANOMALY_THRESHOLD_PATH


ROOT = Path(__file__).resolve().parents[1]
YOLO_CHECKPOINT = ROOT / "models" / "yolov8_best.pt"
AUTOENCODER_CHECKPOINT = AUTOENCODER_CHECKPOINT_PATH
THRESHOLD_PATH = ANOMALY_THRESHOLD_PATH


class InferenceTests(unittest.TestCase):
    def test_autoencoder_checkpoint_loads_and_returns_expected_shape(self) -> None:
        model = load_autoencoder_model(AUTOENCODER_CHECKPOINT)
        output = model(torch.zeros(1, 1, 128, 128))
        self.assertEqual(tuple(output.shape), (1, 1, 128, 128))

    def test_yolo_checkpoint_loads(self) -> None:
        model = load_yolo_model(YOLO_CHECKPOINT)
        self.assertIsNotNone(model.model)

    def test_missing_checkpoints_raise_clear_errors(self) -> None:
        missing = ROOT / "missing-checkpoint.pt"
        with self.assertRaisesRegex(FileNotFoundError, "Autoencoder checkpoint not found"):
            load_autoencoder_model(missing)
        with self.assertRaisesRegex(FileNotFoundError, "YOLO checkpoint not found"):
            load_yolo_model(missing)

    def test_threshold_loads_from_calibration_json(self) -> None:
        self.assertAlmostEqual(load_threshold(THRESHOLD_PATH), 0.020408369880169624)

    def test_threshold_comparison(self) -> None:
        self.assertTrue(exceeds_threshold(0.02, 0.014))
        self.assertFalse(exceeds_threshold(0.014, 0.014))
        with self.assertRaises(ValueError):
            exceeds_threshold(float("nan"), 0.014)

    def test_threshold_rejects_missing_non_numeric_and_non_finite_values(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_threshold(ROOT / "missing-threshold.json")
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / "threshold.json"
            for value in ("not-a-number", float("nan"), -0.1):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    temp_path.write_text(json.dumps({"percentile_95_mse": value}), encoding="utf-8")
                    load_threshold(temp_path)

    def test_preprocess_image_returns_grayscale_128_tensor(self) -> None:
        image = Image.new("RGB", (240, 120), color=(100, 120, 140))
        shared_tensor = preprocess_autoencoder_image(image)
        tensor = preprocess_image(image)
        self.assertEqual(tuple(tensor.shape), (1, 1, 128, 128))
        self.assertEqual(tuple(shared_tensor.shape), (1, 128, 128))
        self.assertTrue(torch.equal(tensor[0], shared_tensor))
        self.assertTrue(torch.isfinite(tensor).all())

    def test_reconstruction_mse_and_error_map_are_calculated(self) -> None:
        class ZeroReconstruction(nn.Module):
            def forward(self, tensor: torch.Tensor) -> torch.Tensor:
                return torch.zeros_like(tensor)

        image = Image.new("RGB", (64, 64), color=(255, 255, 255))
        reconstruction, mse, error_map = reconstruct(ZeroReconstruction(), image)
        self.assertEqual(tuple(reconstruction.shape), (1, 1, 128, 128))
        self.assertAlmostEqual(mse, 1.0)
        self.assertEqual(tuple(error_map.shape), (1, 1, 128, 128))

    def test_reconstruct_accepts_shared_preprocessed_tensor(self) -> None:
        class ZeroReconstruction(nn.Module):
            def forward(self, tensor: torch.Tensor) -> torch.Tensor:
                return torch.zeros_like(tensor)

        image = Image.new("RGB", (64, 64), color=(255, 255, 255))
        preprocessed = preprocess_autoencoder_image(image)
        reconstruction, mse, error_map = reconstruct(ZeroReconstruction(), preprocessed)
        self.assertEqual(tuple(reconstruction.shape), (1, 1, 128, 128))
        self.assertEqual(tuple(error_map.shape), (1, 1, 128, 128))
        self.assertAlmostEqual(mse, 1.0)

    def test_invalid_uploads_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            load_uploaded_image(io.BytesIO(b""), "empty.jpg")
        with self.assertRaisesRegex(ValueError, "corrupted"):
            load_uploaded_image(io.BytesIO(b"not image data"), "corrupt.png")
        with self.assertRaisesRegex(ValueError, "Unsupported image format"):
            load_uploaded_image(io.BytesIO(b"anything"), "image.gif")

        # Pixel-limit guard triggers before full decode
        small_buf = io.BytesIO()
        Image.new("RGB", (32, 32)).save(small_buf, format="PNG")
        with mock.patch("src.inference.MAX_IMAGE_PIXELS", 100):
            with self.assertRaisesRegex(ValueError, "pixel safety limit"):
                load_uploaded_image(io.BytesIO(small_buf.getvalue()), "too_big.png")


if __name__ == "__main__":
    unittest.main()
