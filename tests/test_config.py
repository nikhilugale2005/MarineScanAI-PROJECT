import unittest

from src.config import (
    AUTOENCODER_IMAGE_SIZE,
    BATCH_CHUNK_SIZE,
    DEFAULT_YOLO_CONFIDENCE,
    MAX_BATCH_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    SUPPORTED_IMAGE_SUFFIXES,
    YOLO_IMAGE_SIZE,
    YOLO_NMS_IOU,
)


class ProjectConfigTests(unittest.TestCase):
    def test_shared_runtime_defaults(self) -> None:
        self.assertEqual(AUTOENCODER_IMAGE_SIZE, 128)
        self.assertEqual(YOLO_IMAGE_SIZE, 640)
        self.assertEqual(DEFAULT_YOLO_CONFIDENCE, 0.25)
        self.assertEqual(YOLO_NMS_IOU, 0.5)
        self.assertEqual(BATCH_CHUNK_SIZE, 10)
        self.assertEqual(MAX_BATCH_IMAGE_BYTES, 25 * 1024 * 1024)
        self.assertEqual(MAX_IMAGE_PIXELS, 40_000_000)
        self.assertEqual(SUPPORTED_IMAGE_SUFFIXES, {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})


if __name__ == "__main__":
    unittest.main()
