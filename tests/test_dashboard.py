from __future__ import annotations

import unittest
from io import BytesIO
from pathlib import Path
import tempfile
from unittest.mock import patch

from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

from src import database as review_database


ROOT = Path(__file__).resolve().parents[1]
AUTOENCODER_CHECKPOINT = ROOT / "models" / "sonar_autoencoder.pth"
YOLO_CHECKPOINT = ROOT / "models" / "yolov8_best.pt"
THRESHOLD_PATH = ROOT / "results" / "autoencoder" / "anomaly_threshold.json"
YOLO_EVALUATION_PATH = ROOT / "results" / "evaluations" / "final_20261105" / "yolo_evaluation.json"
AUTOENCODER_EVALUATION_PATH = ROOT / "results" / "evaluations" / "final_20261105" / "autoencoder_evaluation.json"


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
        self.assertTrue(any(button.label == "Open Batch Analysis" for button in app.get("button")))
        overview_metrics = {element.label: element.value for element in app.get("metric")}
        self.assertEqual(overview_metrics["YOLO precision"], "0.712285")
        self.assertEqual(overview_metrics["Images above threshold"], "32 / 630")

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
        evaluation_metrics = {element.label: element.value for element in app.get("metric")}
        self.assertEqual(evaluation_metrics["mAP@50"], "0.655956")
        self.assertEqual(evaluation_metrics["Mean validation MSE"], "0.0062986637")

        navigate_to("Batch Analysis")
        self.assertIn("Batch Analysis", [element.value for element in app.title])
        image_folder_uploader = app.get("file_uploader")[0]
        self.assertEqual(image_folder_uploader.label, "Sonar image folder")
        self.assertTrue(image_folder_uploader.proto.accept_directory)
        with Image.open(self.benchmark_image) as image:
            second_image = BytesIO()
            image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(second_image, format="JPEG")
        image_folder_uploader.set_value(
            [
                (self.benchmark_image.name, self.benchmark_image.read_bytes(), "image/jpeg"),
                ("second_batch_image.jpg", second_image.getvalue(), "image/jpeg"),
            ]
        )
        single_image_uploader = app.get("file_uploader")[2]
        self.assertEqual(single_image_uploader.label, "Upload one sonar image")
        single_image_uploader.set_value(
            (self.benchmark_image.name, self.benchmark_image.read_bytes(), "image/jpeg")
        )
        app.run(timeout=120)
        next(button for button in app.get("button") if button.label == "Create new batch").click()
        app.run(timeout=120)
        self.assertTrue(any("exact duplicate image" in element.value for element in app.info))
        self.assertTrue(any("Upload fields are ready for a new batch." in element.value for element in app.success))
        first_batch_id = app.session_state["active_batch_id"]
        first_batch_workspace = Path(app.session_state["inspection_batch"]["workspace"])
        create_button = next(button for button in app.get("button") if button.label == "Create new batch")
        self.assertTrue(create_button.proto.disabled)
        app.get("file_uploader")[2].set_value(
            (self.benchmark_image.name, self.benchmark_image.read_bytes(), "image/jpeg")
        )
        app.run(timeout=120)
        next(button for button in app.get("button") if button.label == "Create new batch").click()
        app.run(timeout=120)
        self.assertEqual(len(app.session_state["inspection_batches"]), 2)
        second_batch_id = app.session_state["active_batch_id"]
        self.assertNotEqual(first_batch_id, second_batch_id)
        self.assertEqual(len(app.session_state["inspection_batch"]["records"]), 1)
        self.assertTrue(first_batch_workspace.is_dir())
        batch_selector = next(
            element for element in app.selectbox if element.label == "Select active batch"
        )
        batch_selector.set_value(first_batch_id)
        app.run(timeout=120)
        self.assertEqual(app.session_state["active_batch_id"], first_batch_id)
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
        batch_metrics = {element.label: element.value for element in app.get("metric")}
        self.assertEqual(batch_metrics["Completed"], "1")
        self.assertEqual(batch_metrics["Processing failures"], "0")
        next(button for button in app.get("button") if button.label == "Process all remaining images").click()
        app.run(timeout=120)
        batch_metrics = {element.label: element.value for element in app.get("metric")}
        self.assertEqual(batch_metrics["Completed"], "2")
        self.assertEqual(batch_metrics["Processing failures"], "0")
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
        self.assertEqual(len(app.get("dataframe")[0].value), 1)
        next(
            element for element in app.selectbox if element.label == "Select active batch"
        ).set_value(first_batch_id)
        app.run(timeout=120)
        self.assertEqual(app.session_state["active_batch_id"], first_batch_id)
        queue_table = app.get("dataframe")[0]
        self.assertIn("Image", queue_table.proto.button_click_widgets)
        all_priority_names = [
            value.split(" ", 1)[1]
            for value in queue_table.value["Priority"]
        ]
        priority_name = all_priority_names[0]
        selected_priority_table = {
            "High": "High priority",
            "Medium": "Mid priority",
            "Low": "Low priority",
        }[priority_name]
        app.get("segmented_control")[0].set_value(selected_priority_table)
        app.run(timeout=120)
        selected_count = sum(priority == priority_name for priority in all_priority_names)
        if selected_count:
            filtered_table = app.get("dataframe")[0].value
            self.assertEqual(len(filtered_table), selected_count)
            self.assertTrue(all(value.endswith(priority_name) for value in filtered_table["Priority"]))
        else:
            self.assertFalse(app.get("dataframe"))
        other_priority = next(
            option
            for option in ("High priority", "Mid priority", "Low priority")
            if option != selected_priority_table
        )
        app.get("segmented_control")[0].set_value(other_priority)
        app.run(timeout=120)
        other_priority_name = other_priority.split()[0]
        expected_other = "Medium" if other_priority_name == "Mid" else other_priority_name
        other_count = sum(priority == expected_other for priority in all_priority_names)
        if other_count:
            filtered_table = app.get("dataframe")[0].value
            self.assertEqual(len(filtered_table), other_count)
            self.assertTrue(all(value.endswith(expected_other) for value in filtered_table["Priority"]))
        else:
            self.assertFalse(app.get("dataframe"))
        app.get("segmented_control")[0].set_value("All images")
        app.run(timeout=120)
        queue_table = app.get("dataframe")[0]
        priority_ranks = {"High": 0, "Medium": 1, "Low": 2}
        queue_priorities = [value.split(" ", 1)[1] for value in queue_table.value["Priority"]]
        self.assertEqual(queue_priorities, sorted(queue_priorities, key=priority_ranks.get))
        self.assertFalse(any(element.label == "Sort queue" for element in app.selectbox))
        self.assertFalse(any(element.label == "Inspect image" for element in app.selectbox))
        app.session_state["queue_selected_item"] = batch_record["item_id"]
        app.run(timeout=120)
        self.assertTrue(any(batch_record["filename"] in element.value for element in app.markdown))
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

        navigate_to("Inspection History")
        self.assertIn("Inspection History", [element.value for element in app.title])
        history_metrics = {element.label: element.value for element in app.get("metric")}
        self.assertEqual(history_metrics["Total inspected"], "2")
        self.assertEqual(history_metrics["Confirmed"], "1")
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
        history_detail_metrics = {element.label: element.value for element in app.get("metric")}
        self.assertEqual(history_detail_metrics["Detection count"], str(saved_record["detection_count"]))
        self.assertTrue(Path(saved_record["original_path"]).is_file())
        self.assertTrue(Path(saved_record["annotated_path"]).is_file())
        self.assertTrue(Path(saved_record["reconstruction_path"]).is_file())
        self.assertTrue(Path(saved_record["heatmap_path"]).is_file())

        navigate_to("Detection Analytics")
        self.assertFalse([element.value for element in app.exception])
        self.assertIn("Detection Analytics", [element.value for element in app.title])
        navigate_to("Settings / Project Information")
        next(button for button in app.get("button") if button.label == "Clear selected batch and its staged files").click()
        app.run(timeout=120)
        self.assertFalse([element.value for element in app.exception])
        app.run(timeout=120)
        next(button for button in app.get("button") if button.label == "Clear selected batch and its staged files").click()
        app.run(timeout=120)
        self.assertFalse(app.session_state["inspection_batches"])
