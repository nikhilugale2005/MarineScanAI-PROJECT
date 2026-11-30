import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.download_artifacts import download_dataset, download_verified_file, verify_sha256


class ArtifactDownloadTests(unittest.TestCase):
    def test_verify_sha256_accepts_matching_file_and_rejects_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "artifact.bin"
            path.write_bytes(b"artifact")
            expected = hashlib.sha256(b"artifact").hexdigest()
            self.assertEqual(verify_sha256(path, expected), expected)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_sha256(path, "0" * 64)
            with self.assertRaisesRegex(ValueError, "64 hexadecimal"):
                verify_sha256(path, "invalid")

    def test_download_verifies_before_creating_destination_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source.bin"
            destination = root / "downloaded.bin"
            source.write_bytes(b"local test artifact")
            expected = hashlib.sha256(source.read_bytes()).hexdigest()

            actual = download_verified_file(source.as_uri(), destination, expected)
            self.assertEqual(actual, expected)
            self.assertEqual(destination.read_bytes(), source.read_bytes())
            with self.assertRaises(FileExistsError):
                download_verified_file(source.as_uri(), destination, expected)

    def test_checksum_mismatch_leaves_no_destination_or_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source.bin"
            destination = root / "downloaded.bin"
            source.write_bytes(b"local test artifact")

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                download_verified_file(source.as_uri(), destination, "0" * 64)
            self.assertFalse(destination.exists())
            self.assertEqual(list(root.glob(".*.download")), [])

    @patch("scripts.download_artifacts.snapshot_download")
    def test_dataset_download_uses_staging_and_preserves_nonempty_destinations(self, snapshot_download) -> None:
        def write_stub(repo_id: str, repo_type: str, local_dir: str, revision: str | None) -> str:
            self.assertEqual(repo_id, "rehan9599/drishti-sss")
            self.assertEqual(repo_type, "dataset")
            self.assertEqual(revision, "test-revision")
            staged = Path(local_dir)
            staged.mkdir(parents=True)
            (staged / "drishti.yaml").write_text("path: .\n", encoding="utf-8")
            return str(staged)

        snapshot_download.side_effect = write_stub
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            destination = root / "dataset"
            destination.mkdir()
            self.assertEqual(download_dataset(destination, "test-revision"), destination)
            self.assertTrue((destination / "drishti.yaml").is_file())
            with self.assertRaises(FileExistsError):
                download_dataset(destination)
            self.assertEqual(snapshot_download.call_count, 1)


if __name__ == "__main__":
    unittest.main()
