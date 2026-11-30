import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.dataset_qa.compare_boxes import calculate_iou
from scripts.dataset_qa.visualize_annotations import annotate_image


class DatasetVisualizationTests(unittest.TestCase):
    def test_calculate_iou(self) -> None:
        self.assertAlmostEqual(calculate_iou([0, 0, 2, 2], [1, 1, 3, 3]), 1 / 7)
        self.assertEqual(calculate_iou([0, 0, 0, 0], [1, 1, 2, 2]), 0.0)

    def test_annotate_image_writes_yolo_box_visualization(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_path = root / "sample.png"
            label_path = root / "sample.txt"
            output_path = root / "sample_annotated.png"
            Image.new("RGB", (100, 80), "black").save(image_path)
            label_path.write_text("2 0.5 0.5 0.4 0.5\n", encoding="utf-8")

            result = annotate_image(image_path, label_path, output_path)
            self.assertEqual(result, output_path)
            with Image.open(output_path) as annotated:
                self.assertEqual(annotated.size, (100, 80))
                self.assertGreater(len(annotated.getcolors(maxcolors=1000) or []), 1)

            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                annotate_image(image_path, label_path, output_path)


if __name__ == "__main__":
    unittest.main()
