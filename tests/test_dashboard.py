from __future__ import annotations

import unittest
from io import BytesIO
from pathlib import Path
import tempfile
from unittest.mock import patch
import zipfile

from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest
import torch

from src import database as review_database
from src.models.unet import UNet
from src.model_routing import models_for_modality
from src.segmentation import SEGMENTATION_ARCHITECTURE
from src.config import (
    AUTOENCODER_CHECKPOINT_PATH,
    AUTOENCODER_EVALUATION_PATH,
    ANOMALY_THRESHOLD_PATH,
    YOLO_CHECKPOINT_PATH,
    YOLO_EVALUATION_PATH,
)


ROOT = Path(__file__).resolve().parents[1]
AUTOENCODER_CHECKPOINT = AUTOENCODER_CHECKPOINT_PATH
YOLO_CHECKPOINT = YOLO_CHECKPOINT_PATH
THRESHOLD_PATH = ANOMALY_THRESHOLD_PATH


class DashboardWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        required_paths = (
            AUTOENCODER_CHECKPOINT,
            YOLO_CHECKPOINT,
            THRESHOLD_PATH,
            YOLO_EVALUATION_PATH,
            AUTOENCODER_EVALUATION_PATH,
        )
        missing_paths = [str(path.relative_to(ROOT)) for path in required_paths if not path.is_file()]
        self.assertFalse(missing_paths, f"Required application files are missing: {missing_paths}")
        self._database_temp = tempfile.TemporaryDirectory()
        self._image_temp = tempfile.TemporaryDirectory()
        self._database_path_patch = patch.object(
            review_database,
            "DB_PATH",
            Path(self._database_temp.name) / "dashboard_test.db",
        )
        self._database_path_patch.start()
        self.benchmark_image = Path(self._image_temp.name) / "synthetic_sonar.jpg"
        image = Image.new("RGB", (640, 480), color=(18, 38, 52))
        draw = ImageDraw.Draw(image)
        for y in range(24, 480, 32):
            draw.line((0, y, 640, y), fill=(34, 72, 86), width=2)
        draw.ellipse((250, 170, 390, 285), fill=(132, 145, 137), outline=(210, 210, 195), width=3)
        image.save(self.benchmark_image, format="JPEG")

    def tearDown(self) -> None:
        self._database_path_patch.stop()
        self._database_temp.cleanup()
        self._image_temp.cleanup()

    def set_pending_modalities(self, app: AppTest, modality: str) -> None:
        batch_id = app.session_state["active_batch_id"]
        batch = app.session_state["inspection_batches"][batch_id]
        for record in batch["records"]:
            record["modality"] = modality
            record["predicted_modality"] = modality
            record["modality_confidence"] = 0.99
            record["classification_status"] = "Classified"
            record["classification_error"] = None
            record["modality_override"] = False
            record["selected_models"] = list(models_for_modality(modality))
        for key in list(app.session_state):
            if str(key).startswith(
                (
                    f"batch_modality_assignment_{batch_id}",
                    f"batch_model_selection_{batch_id}",
                )
            ):
                del app.session_state[key]
        app.run(timeout=120)

    def test_shipwreck_segmentation_page_explains_missing_checkpoint(self) -> None:
        missing_checkpoint = ROOT / "models" / "not_trained_shipwreck_unet.pth"
        with patch(
            "src.config.SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH",
            missing_checkpoint,
        ):
            app = AppTest.from_file(
                str(ROOT / "app.py"),
                default_timeout=120,
            ).run(timeout=120)
            app.get_by_key("nav_shipwreck_segmentation").click()
            app.run(timeout=120)

        self.assertFalse([element.value for element in app.exception])
        self.assertIn("Shipwreck Segmentation", [element.value for element in app.title])
        self.assertTrue(
            any("checkpoint is not trained yet" in element.value for element in app.warning)
        )
        self.assertTrue(
            any("python -m src.train_unet" in element.value for element in app.code)
        )

    def test_shipwreck_segmentation_page_runs_and_downloads_mask(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "shipwreck_unet.pth"
            model = UNet(base_channels=2)
            torch.save(
                {
                    "architecture": SEGMENTATION_ARCHITECTURE,
                    "model_state": model.state_dict(),
                    "metadata": {"base_channels": 2, "tile_size": 32},
                },
                checkpoint,
            )
            with patch(
                "src.config.SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH",
                checkpoint,
            ):
                app = AppTest.from_file(
                    str(ROOT / "app.py"),
                    default_timeout=120,
                ).run(timeout=120)
                app.get_by_key("nav_shipwreck_segmentation").click()
                app.run(timeout=120)
                image_buffer = BytesIO()
                Image.new("L", (32, 32), 90).save(image_buffer, format="PNG")
                app.get("file_uploader")[0].set_value(
                    [
                        (
                            "sonar.png",
                            image_buffer.getvalue(),
                            "image/png",
                        )
                    ]
                )
                app.run(timeout=120)
                next(
                    button
                    for button in app.get("button")
                    if button.label == "Generate segmentation"
                ).click()
                app.run(timeout=120)

        self.assertFalse([element.value for element in app.exception])
        self.assertTrue(
            any(button.label == "Download binary mask" for button in app.download_button)
        )
        self.assertTrue(
            any(button.label == "Download overlay" for button in app.download_button)
        )

    def test_3d_bathymetry_twin_page_renders_noaa_terrain(self) -> None:
        app = AppTest.from_file(
            str(ROOT / "app.py"),
            default_timeout=120,
        ).run(timeout=120)
        app.get_by_key("nav_3d_bathymetry_twin").click()
        app.run(timeout=120)

        self.assertFalse([element.value for element in app.exception])
        self.assertIn("3D Bathymetry Twin", [element.value for element in app.title])
        metrics = {element.label: element.value for element in app.get("metric")}
        self.assertIn("XYZ soundings", metrics)
        self.assertEqual(metrics["XYZ soundings"], "165,701")

    def test_camera_and_sensor_fusion_pages_render(self) -> None:
        app = AppTest.from_file(
            str(ROOT / "app.py"),
            default_timeout=120,
        ).run(timeout=120)
        app.get_by_key("nav_camera_inspection").click()
        app.run(timeout=120)
        self.assertFalse([element.value for element in app.exception])
        self.assertIn("Camera Inspection", [element.value for element in app.title])

        app.get_by_key("nav_sensor_fusion").click()
        app.run(timeout=120)
        self.assertFalse([element.value for element in app.exception])
        self.assertIn("Sensor Fusion", [element.value for element in app.title])

    def test_upload_analysis_and_download_controls(self) -> None:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run(timeout=120)

        def navigate_to(page: str) -> None:
            page_key = page.lower().replace(" / ", "_").replace(" ", "_")
            app.get_by_key(f"nav_{page_key}").click()
            app.run(timeout=120)

        self.assertFalse([element.value for element in app.exception])
        self.assertIn("Dashboard", [element.value for element in app.title])
        for group_key in ("nav-batch-group", "nav-analytics-group"):
            self.assertIsNotNone(app.get_by_key(group_key))
        page_button_labels = [button.label for button in app.get("button")]
        self.assertFalse(any("Image Inspection" in label for label in page_button_labels))
        self.assertFalse(any("Reconstruction Analysis" in label for label in page_button_labels))
        self.assertTrue(any("Sonar intelligence" in element.value for element in app.markdown))
        self.assertFalse(any("MODEL STATUS" in element.value for element in app.markdown))
        self.assertFalse(any("Provisional MSE cutoff" in element.value for element in app.caption))
        dashboard_markdown = [element.value for element in app.markdown]
        self.assertFalse(any("System status" in value or "Analysis workflow" in value for value in dashboard_markdown))
        self.assertFalse(any("Platform readiness" in value or "Model evidence" in value for value in dashboard_markdown))
        self.assertFalse(any("Last evaluated" in value for value in dashboard_markdown))
        self.assertTrue(any(button.label == "Open Batch Analysis" for button in app.get("button")))
        self.assertFalse(app.get("metric"))

        app.sidebar.toggle[0].set_value(True)
        app.run(timeout=120)
        self.assertFalse([element.value for element in app.exception])
        self.assertTrue(app.session_state["presentation_mode"])
        app.sidebar.toggle[0].set_value(False)
        app.run(timeout=120)
        self.assertFalse([element.value for element in app.exception])

        navigate_to("Model Evaluation")
        self.assertFalse([element.value for element in app.exception])
        self.assertIn("Model Evaluation", [element.value for element in app.title])
        self.assertTrue(
            any("Last evaluated" in element.value for element in app.markdown)
        )
        evaluation_metrics = {element.label: element.value for element in app.get("metric")}
        self.assertEqual(evaluation_metrics["mAP@50"], "0.655956")
        self.assertEqual(evaluation_metrics["Mean validation MSE"], "0.0062986637")

        navigate_to("Batch Analysis")
        self.assertIn("Batch Analysis", [element.value for element in app.title])
        self.assertEqual(len(app.get("file_uploader")), 1)
        self.assertTrue(
            any(
                slider.label == "Detector confidence threshold for this batch"
                for slider in app.slider
            )
        )
        self.assertTrue(
            any(
                input_widget.label == "Provisional sonar MSE review threshold for this batch"
                for input_widget in app.number_input
            )
        )
        self.assertFalse(
            any(
                "Images and generated outputs are staged temporarily" in item.value
                for item in app.info
            )
        )
        upload_widget = app.get("file_uploader")[0]
        self.assertEqual(upload_widget.label, "Images, folders, or ZIP archives")
        self.assertTrue(upload_widget.proto.accept_directory)
        with Image.open(self.benchmark_image) as image:
            second_image = BytesIO()
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(second_image, format="JPEG")
        duplicate_archive = BytesIO()
        with zipfile.ZipFile(duplicate_archive, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("nested/duplicate.jpg", self.benchmark_image.read_bytes())
            archive.writestr("root_second.jpg", second_image.getvalue())
        upload_widget.set_value(
            [
                (self.benchmark_image.name, self.benchmark_image.read_bytes(), "image/jpeg"),
                ("duplicate.zip", duplicate_archive.getvalue(), "application/zip"),
            ]
        )
        app.run(timeout=120)
        next(button for button in app.get("button") if button.label == "Create new batch").click()
        app.run(timeout=120)
        self.assertTrue(
            any("exact duplicate image" in element.value for element in app.caption)
        )
        self.assertTrue(any("Upload fields are ready for a new batch." in element.value for element in app.success))
        first_batch_id = app.session_state["active_batch_id"]
        first_batch_workspace = Path(app.session_state["inspection_batch"]["workspace"])
        create_button = next(button for button in app.get("button") if button.label == "Create new batch")
        self.assertTrue(create_button.proto.disabled)
        app.get("file_uploader")[0].set_value(
            [(self.benchmark_image.name, self.benchmark_image.read_bytes(), "image/jpeg")]
        )
        app.run(timeout=120)
        next(button for button in app.get("button") if button.label == "Create new batch").click()
        app.run(timeout=120)
        self.assertEqual(len(app.session_state["inspection_batches"]), 2)
        second_batch_id = app.session_state["active_batch_id"]
        self.assertNotEqual(first_batch_id, second_batch_id)
        self.assertEqual(len(app.session_state["inspection_batch"]["records"]), 1)
        batch_image_table = next(
            table for table in app.get("dataframe")
            if {
                "Image",
                "Predicted modality",
                "Selected modality",
                "Processing",
            }.issubset(table.value.columns)
        )
        self.assertEqual(batch_image_table.proto.row_height, 42)
        self.assertEqual(len(batch_image_table.value), 1)
        self.assertTrue(first_batch_workspace.is_dir())
        batch_selector = next(
            element for element in app.selectbox if element.label == "Select active batch"
        )
        batch_selector.set_value(first_batch_id)
        app.run(timeout=120)
        self.assertEqual(app.session_state["active_batch_id"], first_batch_id)
        first_record = app.session_state["inspection_batch"]["records"][0]
        self.assertIn("predicted_modality", first_record)
        if not models_for_modality(first_record["modality"]):
            self.assertTrue(
                next(
                    button for button in app.get("button")
                    if button.label == "Process selected images"
                ).proto.disabled
            )
        self.set_pending_modalities(app, "Sonar")
        self.assertFalse(
            next(
                button for button in app.get("button")
                if button.label == "Process selected images"
            ).proto.disabled
        )
        batch_size = next(element for element in app.get("number_input") if element.label == "Images to process")
        batch_size.set_value(1)
        app.run(timeout=120)
        self.assertEqual(batch_size.value, 1)
        self.assertTrue(any(button.label == "Process all remaining images" for button in app.get("button")))
        next(button for button in app.get("button") if button.label == "Process selected images").click()
        app.run(timeout=120)
        self.assertFalse([element.value for element in app.exception])
        self.assertTrue(any("Download results CSV" == button.label for button in app.get("download_button")))
        self.assertTrue(any("Download summary JSON" == button.label for button in app.get("download_button")))
        batch_status_summary = "\n".join(
            element.value for element in app.caption
        )
        self.assertIn("Images staged: 2", batch_status_summary)
        self.assertIn("Completed: 1", batch_status_summary)
        self.assertIn("Processing failures: 0", batch_status_summary)
        next(button for button in app.get("button") if button.label == "Process all remaining images").click()
        app.run(timeout=120)
        batch_status_summary = "\n".join(
            element.value for element in app.caption
        )
        self.assertIn("Completed: 2", batch_status_summary)
        self.assertIn("Processing failures: 0", batch_status_summary)
        batch_record = app.session_state["inspection_batch"]["records"][0]
        self.assertAlmostEqual(
            app.session_state["inspection_batch"]["threshold"],
            0.01457054503262043,
        )
        self.assertEqual(batch_record["detection_count"], len(batch_record["detections"]))
        self.assertGreater(batch_record["mse"], 0.0)
        self.assertTrue(batch_record["annotated_path"])
        self.assertTrue(batch_record["reconstruction_path"])
        self.assertTrue(batch_record["heatmap_path"])
        export_selector = next(
            element for element in app.multiselect if element.label == "Images to include in ZIP export"
        )
        export_selector.set_value([batch_record["item_id"]])
        app.run(timeout=120)
        export_buttons = {button.label: button for button in app.get("download_button")}
        self.assertIn("Download selected images and model outputs", export_buttons)
        self.assertNotEqual(
            export_buttons["Download selected images and model outputs"].proto.url,
            export_buttons["Download results CSV"].proto.url,
        )

        navigate_to("Inspection Queue")
        self.assertFalse([element.value for element in app.exception])
        self.assertIn("Inspection Queue", [element.value for element in app.title])
        queue_batch_selector = next(
            element for element in app.selectbox if element.label == "Select active batch"
        )
        queue_batch_selector.set_value(second_batch_id)
        app.run(timeout=120)
        self.assertEqual(app.session_state["active_batch_id"], second_batch_id)
        queue_table = next(
            table for table in app.get("dataframe")
            if "Priority" in table.value.columns
        )
        self.assertEqual(len(queue_table.value), 1)
        next(
            element for element in app.selectbox if element.label == "Select active batch"
        ).set_value(first_batch_id)
        app.run(timeout=120)
        self.assertEqual(app.session_state["active_batch_id"], first_batch_id)
        queue_table = next(
            table for table in app.get("dataframe")
            if "Priority" in table.value.columns
        )
        self.assertIn("Image", queue_table.proto.button_click_widgets)
        self.assertEqual(queue_table.proto.row_height, 42)
        self.assertEqual(
            len(queue_table.value),
            len(app.session_state["inspection_batch"]["records"]),
        )
        self.assertFalse(app.get("segmented_control"))
        priority_ranks = {"High": 0, "Medium": 1, "Low": 2}
        queue_priorities = list(queue_table.value["Priority"])
        self.assertEqual(queue_priorities, sorted(queue_priorities, key=priority_ranks.get))
        self.assertFalse(any(element.label == "Sort queue" for element in app.selectbox))
        self.assertFalse(any(element.label == "Inspect image" for element in app.selectbox))
        app.session_state["queue_selected_item"] = batch_record["item_id"]
        app.run(timeout=120)
        self.assertFalse([element.value for element in app.exception])
        self.assertTrue(any(batch_record["filename"] in element.value for element in app.markdown))
        self.assertTrue(
            any("Detected: Sonar (99.0% confidence)" in element.value for element in app.caption)
        )
        detail_tabs = {tab.label for tab in app.get("tab")}
        self.assertTrue(
            {
                "Image Evidence",
                "Shipwreck Segmentation",
                "Camera Inspection",
                "Sensor Fusion",
                "3D Bathymetry Twin",
                "3D Sonar & Twin",
                "Detections",
                "Human Review",
            }.issubset(detail_tabs),
            f"Rendered tab labels: {detail_tabs}",
        )
        evidence_markdown = [element.value for element in app.markdown]
        self.assertTrue(any("Sonar YOLO output" in value for value in evidence_markdown))
        self.assertTrue(
            any("Sonar autoencoder output" in value for value in evidence_markdown)
        )
        self.assertEqual(
            batch_record["model_status"]["camera_yolo"],
            "Not applicable for Sonar",
        )
        self.assertEqual(
            batch_record["model_status"]["shipwreck_unet"],
            "Not run in batch: separate task-specific workflow",
        )
        human_review_markdown = "\n".join(
            [element.value for element in app.markdown]
            + [element.value for element in app.caption]
        )
        self.assertIn("AI evidence", human_review_markdown)
        self.assertIn(
            "They do not determine or recommend a human decision.",
            human_review_markdown,
        )
        self.assertNotIn("Recommended Action", human_review_markdown)
        self.assertNotIn("strengthens the case for **Confirmed**", human_review_markdown)
        human_review_metrics = {
            element.label: element.value for element in app.get("metric")
        }
        self.assertEqual(
            human_review_metrics["Detector confidence threshold"],
            f"{app.session_state['inspection_batch']['confidence']:.2f}",
        )
        self.assertEqual(
            human_review_metrics["Provisional sonar MSE threshold"],
            f"{app.session_state['inspection_batch']['threshold']:.10f}",
        )
        evidence_tables = [
            element.value
            for element in app.get("dataframe")
            if "Class" in element.value.columns
            and "YOLO confidence" in element.value.columns
        ]
        if batch_record["detections"]:
            self.assertTrue(evidence_tables)
            first_detection = batch_record["detections"][0]
            self.assertTrue(
                any(
                    row["Class"] == first_detection["class_name"].replace("_", " ")
                    and row["YOLO confidence"]
                    == f"{first_detection['confidence']:.4f}"
                    for row in evidence_tables[0].to_dict(orient="records")
                )
            )
        else:
            self.assertTrue(
                any(
                    "No detections were returned by the applicable detector."
                    in element.value
                    for element in app.info
                )
            )
        for reason in batch_record["reasons"]:
            self.assertIn(reason, human_review_markdown)
        queue_messages = [item.value for item in (*app.info, *app.warning)]
        self.assertFalse(
            any(
                "No objects were detected at the selected confidence threshold."
                in message
                or "Reconstruction MSE exceeds the provisional review threshold."
                in message
                for message in queue_messages
            )
        )
        self.assertFalse(any(batch_record["sha256"] in item.value for item in app.caption))
        self.assertIn(
            f"queue_{batch_record['item_id']}_selected_detection",
            app.session_state,
        )
        status_widget = next(element for element in app.selectbox if element.label == "Reviewer decision")
        status_widget.set_value("Confirmed")
        app.get("text_area")[0].set_value("Checked during automated workflow test.")
        app.run(timeout=120)
        next(button for button in app.get("button") if button.label == "Save review record").click()
        app.run(timeout=120)
        self.assertTrue(any("Reviewer decision saved to the scan database" in element.value for element in app.success))
        reviewed_record = app.session_state["inspection_batch"]["records"][0]
        self.assertEqual(reviewed_record["review_status"], "Confirmed")
        self.assertEqual(reviewed_record["review_notes"], "Checked during automated workflow test.")
        saved_record = review_database.get_scan(reviewed_record["scan_id"])
        self.assertIsNotNone(saved_record)
        self.assertEqual(saved_record["review_status"], "Confirmed")
        self.assertEqual(saved_record["reviewer_notes"], "Checked during automated workflow test.")

        navigate_to("Camera Inspection")
        self.assertFalse([element.value for element in app.exception])
        self.assertTrue(
            any(
                "Camera models are not run on this non-camera image." in item.value
                for item in app.info
            )
        )

        navigate_to("Inspection History")
        self.assertIn("Inspection History", [element.value for element in app.title])
        history_metrics = {element.label: element.value for element in app.get("metric")}
        self.assertEqual(history_metrics["Total inspected"], "2")
        self.assertEqual(history_metrics["Confirmed"], "1")
        history_table = app.get("dataframe")[0]
        self.assertIn("Time (UTC)", history_table.value.columns)
        self.assertIn("Image", history_table.proto.button_click_widgets)
        self.assertIn("Delete", history_table.proto.button_click_widgets)
        self.assertEqual(history_table.proto.row_height, 42)
        self.assertEqual(len(history_table.value), 2)
        app.get("segmented_control")[0].set_value("Confirmed")
        app.run(timeout=120)
        self.assertEqual(len(app.get("dataframe")[0].value), 1)
        app.get("text_input")[0].set_value("no-such-image")
        app.run(timeout=120)
        self.assertEqual(len(app.get("dataframe")[0].value), 0)
        app.get("text_input")[0].set_value("")
        app.run(timeout=120)
        app.session_state["history_selected_scan"] = reviewed_record["scan_id"]
        app.run(timeout=120)
        self.assertFalse([element.value for element in app.exception])
        self.assertTrue(any("Image Information" in element.value for element in app.markdown))
        self.assertTrue(Path(saved_record["original_path"]).is_file())
        self.assertTrue(Path(saved_record["annotated_path"]).is_file())
        self.assertTrue(Path(saved_record["reconstruction_path"]).is_file())
        self.assertTrue(Path(saved_record["heatmap_path"]).is_file())
        app.session_state["queue_history_scan_id"] = reviewed_record["scan_id"]
        app.session_state["navigation_page"] = "Inspection Queue"
        app.run(timeout=120)
        self.assertEqual(app.session_state["navigation_page"], "Inspection Queue")
        self.assertEqual(
            app.session_state["queue_history_scan_id"],
            reviewed_record["scan_id"],
        )
        self.assertFalse([element.value for element in app.exception])
        self.assertTrue(any("Opened from Inspection History." in item.value for item in app.caption))
        self.assertTrue(any("Sonar YOLO output" in item.value for item in app.markdown))
        queue_metrics = {element.label: element.value for element in app.get("metric")}
        self.assertEqual(queue_metrics["Detector output count"], str(saved_record["detection_count"]))
        self.assertEqual(
            queue_metrics["Detector confidence threshold"],
            f"{saved_record['yolo_conf']:.2f}",
        )
        self.assertEqual(
            queue_metrics["Provisional sonar MSE threshold"],
            f"{saved_record['mse_threshold']:.10f}",
        )

        navigate_to("Camera Inspection")
        self.assertFalse([element.value for element in app.exception])
        self.assertTrue(
            any(
                "Camera models are not run on this non-camera image." in item.value
                for item in app.info
            )
        )

        navigate_to("Inspection History")
        app.get("segmented_control")[0].set_value("All inspected images")
        app.run(timeout=120)
        app.session_state["history_selected_scan"] = reviewed_record["scan_id"]
        app.run(timeout=120)
        history_decision_widget = next(
            element for element in app.selectbox
            if element.label == "Reviewer decision"
        )
        history_decision_widget.set_value("Uncertain")
        app.get("text_area")[0].set_value("Updated from Inspection History.")
        app.run(timeout=120)
        next(
            button for button in app.get("button")
            if button.label == "Save history review"
        ).click()
        app.run(timeout=120)
        updated_record = review_database.get_scan(reviewed_record["scan_id"])
        self.assertEqual(updated_record["review_status"], "Uncertain")
        self.assertEqual(
            updated_record["reviewer_notes"],
            "Updated from Inspection History.",
        )
        self.assertEqual(batch_record["review_status"], "Uncertain")
        self.assertEqual(
            batch_record["review_notes"],
            "Updated from Inspection History.",
        )
        navigate_to("Inspection Queue")
        self.assertEqual(
            next(
                element for element in app.selectbox
                if element.label == "Reviewer decision"
            ).value,
            "Uncertain",
        )
        self.assertEqual(
            app.get_by_key(
                f"review_notes_history_{reviewed_record['scan_id']}"
            ).value,
            "Updated from Inspection History.",
        )
        self.assertFalse([element.value for element in app.exception])

        navigate_to("Camera Inspection")
        self.assertFalse([element.value for element in app.exception])
        self.assertTrue(
            any(
                "Camera models are not run on this non-camera image." in item.value
                for item in app.info
            )
        )

        navigate_to("Inspection History")
        app.get("segmented_control")[0].set_value("Uncertain")
        app.run(timeout=120)
        app.session_state["history_pending_delete"] = reviewed_record["scan_id"]
        app.run(timeout=120)
        self.assertEqual(
            app.session_state["history_pending_delete"],
            reviewed_record["scan_id"],
        )
        self.assertTrue(
            any(
                "Unreferenced saved image and model-output files will be removed" in item.value
                for item in app.warning
            )
        )
        app.get_by_key(
            f"history_confirm_delete_{reviewed_record['scan_id']}"
        ).click()
        app.run(timeout=120)
        self.assertIsNone(review_database.get_scan(reviewed_record["scan_id"]))
        self.assertFalse(Path(saved_record["original_path"]).exists())

        navigate_to("Detection Analytics")
        self.assertFalse([element.value for element in app.exception])
        self.assertIn("Detection Analytics", [element.value for element in app.title])
        analytics_metrics = {
            element.label: element.value for element in app.get("metric")
        }
        self.assertEqual(analytics_metrics["Human decisions saved"], "1")
        navigate_to("Settings / Project Information")
        next(button for button in app.get("button") if button.label == "Clear selected batch and its staged files").click()
        app.run(timeout=120)
        self.assertFalse([element.value for element in app.exception])
        app.run(timeout=120)
        next(button for button in app.get("button") if button.label == "Clear selected batch and its staged files").click()
        app.run(timeout=120)
        self.assertFalse(app.session_state["inspection_batches"])
