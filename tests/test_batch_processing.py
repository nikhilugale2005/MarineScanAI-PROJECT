from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.batch_processing import (
    inspection_priority_signals,
    process_all_pending,
    review_category,
    stage_uploads,
)
from src.model_routing import models_for_modality


class BatchProcessingTests(unittest.TestCase):
    def test_model_routing_keeps_sonar_and_camera_pipelines_separate(self) -> None:
        self.assertEqual(
            models_for_modality("Sonar"),
            ("sonar_yolo", "autoencoder"),
        )
        self.assertEqual(
            models_for_modality("Underwater camera"),
            ("camera_yolo", "deeplabv3", "resnet18", "efficientnet_b0"),
        )
        self.assertEqual(models_for_modality("Not selected"), ())
        with self.assertRaisesRegex(ValueError, "Unsupported image modality"):
            models_for_modality("Bathymetry")

    def test_stages_direct_and_zip_images_and_deduplicates_content(self) -> None:
        archive_bytes = io.BytesIO()
        with zipfile.ZipFile(archive_bytes, "w") as archive:
            archive.writestr("survey/second.png", b"second-image")
            archive.writestr("../escaped.jpg", b"unsafe")
            archive.writestr("notes.txt", b"not an image")

        with tempfile.TemporaryDirectory() as temp_dir:
            result = stage_uploads(
                [
                    ("first.jpg", b"first-image"),
                    ("same-content.png", b"first-image"),
                    ("survey.zip", archive_bytes.getvalue()),
                ],
                Path(temp_dir),
            )

            self.assertEqual(result["image_count"], 2)
            self.assertEqual(len(result["duplicates"]), 1)
            self.assertTrue(any("unsafe ZIP path" in item for item in result["errors"]))
            self.assertTrue(any("unsupported ZIP entry" in item for item in result["errors"]))
            for item in result["items"]:
                staged_path = Path(item["path"])
                self.assertEqual(staged_path.parent, Path(temp_dir))
                self.assertTrue(staged_path.is_file())

    def test_rejects_upload_and_expanded_size_limits(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "upload limit"):
                stage_uploads(
                    [("image.jpg", b"12345")],
                    Path(temp_dir),
                    max_upload_bytes=4,
                )

        archive_bytes = io.BytesIO()
        with zipfile.ZipFile(archive_bytes, "w") as archive:
            archive.writestr("large.jpg", b"123456")
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "expanded-size limit"):
                stage_uploads(
                    [("first.jpg", b"123"), ("survey.zip", archive_bytes.getvalue())],
                    Path(temp_dir),
                    max_total_bytes=5,
                )
            # Atomic failure leaves no orphaned staged files behind
            self.assertEqual(list(Path(temp_dir).iterdir()), [])

    def test_skips_empty_image_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = stage_uploads(
                [("empty.jpg", b""), ("valid.jpg", b"valid-image-bytes")],
                Path(temp_dir),
            )
            self.assertEqual(result["image_count"], 1)
            self.assertTrue(any("empty file" in msg for msg in result["errors"]))

    def test_rejects_batches_without_supported_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "No readable supported images"):
                stage_uploads([("notes.txt", b"text")], Path(temp_dir))

    def test_review_categories_are_explainable_and_independent(self) -> None:
        category, reasons = review_category(2, 0.02, 0.01, [0.8, 0.7])
        self.assertEqual(category, "Review First")
        self.assertTrue(any("MSE" in reason for reason in reasons))

        category, reasons = review_category(0, 0.005, 0.01, [])
        self.assertEqual(category, "Review")
        self.assertTrue(any("No objects" in reason for reason in reasons))

        category, _ = review_category(1, 0.005, 0.01, [0.9])
        self.assertEqual(category, "No Model Flag")

        category, reasons = review_category(1, 0.005, 0.01, [0.2])
        self.assertEqual(category, "Review")
        self.assertTrue(any("below 0.50" in reason for reason in reasons))

        category, _ = review_category(1, 0.01, 0.01, [0.9])
        self.assertEqual(category, "No Model Flag")

        category, reasons = review_category(1, 0.005, None, [0.9])
        self.assertEqual(category, "Review")
        self.assertTrue(any("threshold is unavailable" in reason for reason in reasons))

        category, reasons = review_category(
            1,
            None,
            0.01,
            [],
            autoencoder_error="CUDA out of memory",
        )
        self.assertEqual(category, "Processing Failed")
        self.assertEqual(reasons, ["autoencoder inference failed"])

    def test_review_reasons_include_actual_confidence_and_mse_values(self) -> None:
        category, reasons = review_category(2, 0.02, 0.01, [0.25, 0.8])

        self.assertEqual(category, "Review First")
        self.assertIn(
            "1 detection(s) have confidence below 0.50: 0.2500.",
            reasons,
        )
        self.assertIn(
            "Reconstruction MSE (0.0200000000) exceeds the provisional review threshold "
            "(0.0100000000).",
            reasons,
        )

    def test_inspection_priorities_follow_the_signal_matrix(self) -> None:
        threshold = 0.01
        cases = (
            (1, 0.011, [0.2], "Processed", ("Low confidence", "High error", "High")),
            (0, 0.011, [], "Processed", ("No detection", "High error", "High")),
            (1, 0.011, [0.9], "Processed", ("High confidence", "High error", "High")),
            (1, 0.002, [0.2], "Processed", ("Low confidence", "Normal error", "Medium")),
            (0, 0.002, [], "Processed", ("No detection", "Normal error", "Medium")),
            (1, 0.002, [0.75], "Processed", ("High confidence", "Normal error", "Low")),
            (1, 0.0075, [0.6], "Processed", ("Medium confidence", "Medium error", "Medium")),
            (1, 0.011, [0.6], "Processed", ("Medium confidence", "High error", "High")),
            (1, 0.005, [0.2], "Processed", ("Low confidence", "Medium error", "Medium")),
            (1, 0.0075, [0.9], "Processed", ("High confidence", "Medium error", "Medium")),
            (1, 0.002, [0.9], "Pending", ("Unavailable", "Unavailable", "High")),
        )
        for detection_count, mse, scores, status, expected in cases:
            with self.subTest(detection_count=detection_count, mse=mse, scores=scores, status=status):
                self.assertEqual(
                    inspection_priority_signals(
                        detection_count,
                        mse,
                        threshold,
                        scores,
                        processing_status=status,
                    ),
                    expected,
                )

        self.assertEqual(
            inspection_priority_signals(
                1,
                0.002,
                None,
                [0.9],
                processing_status="Processed",
            ),
            ("High confidence", "Unavailable", "High"),
        )

    def test_process_all_pending_continues_across_chunks(self) -> None:
        batch = {
            "records": [
                {"processing_status": "Pending"}
                for _ in range(23)
            ]
        }
        chunk_limits = []

        def process_chunk(limit: int) -> None:
            chunk_limits.append(limit)
            remaining = limit
            for record in batch["records"]:
                if record["processing_status"] == "Pending" and remaining:
                    record["processing_status"] = "Processed"
                    remaining -= 1

        process_all_pending(batch, process_chunk, chunk_size=10)

        self.assertEqual(chunk_limits, [10, 10, 3])
        self.assertTrue(all(record["processing_status"] == "Processed" for record in batch["records"]))

    def test_process_all_pending_reports_a_stalled_chunk(self) -> None:
        batch = {"records": [{"processing_status": "Pending"}]}

        with self.assertRaisesRegex(RuntimeError, "made no progress"):
            process_all_pending(batch, lambda limit: None, chunk_size=1)


if __name__ == "__main__":
    unittest.main()
