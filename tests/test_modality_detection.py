from __future__ import annotations

import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
import torch

from src.modality_detection import (
    SONAR,
    UNDERWATER_CAMERA,
    UNKNOWN_MODALITY,
    classify_modality_batch,
    classify_modality_scores,
)
from src.train_modality_classifier import select_confidence_threshold
from src.model_routing import (
    apply_modality_choice,
    models_for_modality,
    validate_selected_models,
)
from ui import multimodal_views


class ModalityDetectionTests(unittest.TestCase):
    def test_confident_scores_resolve_sonar_and_camera_images_independently(self) -> None:
        results = classify_modality_batch(
            [[0.97, 0.03], [0.02, 0.98]],
            confidence_threshold=0.8,
        )

        self.assertEqual(
            [result["predicted_modality"] for result in results],
            [SONAR, UNDERWATER_CAMERA],
        )
        self.assertEqual(
            [result["classification_status"] for result in results],
            ["Classified", "Classified"],
        )
        self.assertEqual(results[0]["modality_confidence"], 0.97)
        self.assertEqual(results[1]["modality_confidence"], 0.98)

    def test_low_confidence_prediction_is_unknown_not_auto_routed(self) -> None:
        result = classify_modality_scores(
            [0.55, 0.45],
            confidence_threshold=0.8,
        )

        self.assertEqual(result["predicted_modality"], UNKNOWN_MODALITY)
        self.assertEqual(result["classification_status"], "Uncertain")
        self.assertAlmostEqual(result["modality_confidence"], 0.55)
        self.assertEqual(models_for_modality(result["predicted_modality"]), ())

    def test_manual_override_changes_compatible_model_choices(self) -> None:
        record = {
            "predicted_modality": SONAR,
            "modality": SONAR,
            "selected_models": list(models_for_modality(SONAR)),
        }

        apply_modality_choice(record, UNDERWATER_CAMERA)

        self.assertTrue(record["modality_override"])
        self.assertEqual(record["modality"], UNDERWATER_CAMERA)
        self.assertEqual(
            record["selected_models"],
            list(models_for_modality(UNDERWATER_CAMERA)),
        )
        record["selected_models"] = ["camera_yolo", "resnet18"]
        self.assertEqual(
            validate_selected_models(record["modality"], record["selected_models"]),
            ("camera_yolo", "resnet18"),
        )

    def test_unknown_image_requires_manual_choice_before_model_routing(self) -> None:
        record = {
            "predicted_modality": UNKNOWN_MODALITY,
            "modality": UNKNOWN_MODALITY,
            "selected_models": [],
        }
        with self.assertRaisesRegex(ValueError, "Confirm Sonar"):
            validate_selected_models(record["modality"], record["selected_models"])

        apply_modality_choice(record, SONAR)

        self.assertTrue(record["modality_override"])
        self.assertEqual(record["selected_models"], list(models_for_modality(SONAR)))
        record["selected_models"] = ["sonar_yolo"]
        self.assertEqual(
            validate_selected_models(record["modality"], record["selected_models"]),
            ("sonar_yolo",),
        )

    def test_incompatible_models_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "incompatible"):
            validate_selected_models(SONAR, ["camera_yolo"])

    def test_camera_runner_executes_only_the_selected_compatible_model(self) -> None:
        fake_model = Mock()
        fake_model.names = {}
        fake_model.predict.return_value = [SimpleNamespace(boxes=None)]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            checkpoint = root / "models" / "seaclear_camera_yolo.pt"
            checkpoint.parent.mkdir()
            checkpoint.touch()
            with (
                patch.object(multimodal_views, "ROOT_DIR", root),
                patch.object(multimodal_views, "_load_camera_yolo", return_value=fake_model),
            ):
                result = multimodal_views.run_camera_models(
                    Image.new("RGB", (32, 32)),
                    device=torch.device("cpu"),
                    confidence=0.25,
                    selected_models=("camera_yolo",),
                )

        fake_model.predict.assert_called_once()
        self.assertEqual(result["model_status"]["camera_yolo"], "Processed")
        for model_name in ("deeplabv3", "resnet18", "efficientnet_b0"):
            self.assertEqual(result["model_status"][model_name], "Not selected by operator")

    def test_invalid_probability_shapes_and_values_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            classify_modality_batch([[0.7, 0.2, 0.1]], confidence_threshold=0.8)
        with self.assertRaisesRegex(ValueError, "finite"):
            classify_modality_scores([float("nan"), 0.1], confidence_threshold=0.8)

    def test_selected_threshold_allows_low_confidence_abstention(self) -> None:
        logits = torch.tensor([[4.0, 0.0], [0.0, 4.0]])
        labels = torch.tensor([0, 1])

        threshold, report = select_confidence_threshold(logits, labels)

        self.assertGreater(threshold, 0.5)
        self.assertEqual(report["abstention"]["coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
