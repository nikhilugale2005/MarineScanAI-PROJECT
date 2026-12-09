from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import BinaryIO
from urllib.request import urlopen

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATASET_ROOT, YOLO_CHECKPOINT_PATH


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> str:
    expected = expected_sha256.lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Expected SHA-256 must contain exactly 64 hexadecimal characters.")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}.")
    return actual


def _copy_response(source: BinaryIO, destination: Path) -> str:
    digest = hashlib.sha256()
    with destination.open("wb") as target:
        while chunk := source.read(1024 * 1024):
            target.write(chunk)
            digest.update(chunk)
    return digest.hexdigest()


def download_verified_file(url: str, destination: Path, expected_sha256: str) -> str:
    """Download a single artifact to a new path and verify its supplied SHA-256."""
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {destination}")
    expected = expected_sha256.lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Expected SHA-256 must contain exactly 64 hexadecimal characters.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".download",
        dir=destination.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        with urlopen(url, timeout=60) as response:
            actual = _copy_response(response, temporary_path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: expected {expected}, got {actual}.")
        try:
            os.link(temporary_path, destination)
        except FileExistsError as exc:
            raise FileExistsError(f"Refusing to overwrite existing artifact: {destination}") from exc
        except PermissionError:
            # Filesystems or environments that restrict hard links still preserve atomic no-overwrite creation via 'xb'.
            try:
                with temporary_path.open("rb") as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target)
            except FileExistsError as exc:
                raise FileExistsError(f"Refusing to overwrite existing artifact: {destination}") from exc
            except Exception:
                destination.unlink(missing_ok=True)
                raise
        return actual
    finally:
        temporary_path.unlink(missing_ok=True)


def download_dataset(destination: Path, revision: str | None = None) -> Path:
    """Download the DRISHTI dataset into an empty destination directory."""
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty dataset directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.download-", dir=destination.parent) as temp_dir:
        staged_directory = Path(temp_dir) / "dataset"
        snapshot_download(
            repo_id="rehan9599/drishti-sss",
            repo_type="dataset",
            local_dir=str(staged_directory),
            revision=revision,
        )
        if destination.exists():
            destination.rmdir()
        os.rename(staged_directory, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download project data or an externally hosted model checkpoint."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_ROOT)
    parser.add_argument("--dataset-revision")
    parser.add_argument("--skip-dataset", action="store_true")
    parser.add_argument("--model-url", help="Optional approved model artifact URL.")
    parser.add_argument("--model-sha256", help="Required when --model-url is provided.")
    parser.add_argument("--model-output", type=Path, default=YOLO_CHECKPOINT_PATH)
    args = parser.parse_args()

    if (args.model_url is None) != (args.model_sha256 is None):
        parser.error("--model-url and --model-sha256 must be provided together.")
    if args.skip_dataset and args.model_url is None:
        parser.error("Choose a dataset download or provide --model-url.")

    if not args.skip_dataset:
        downloaded = download_dataset(args.dataset_dir, args.dataset_revision)
        print(f"Dataset snapshot downloaded to {downloaded}")
    if args.model_url:
        checksum = download_verified_file(args.model_url, args.model_output, args.model_sha256)
        print(f"Verified model SHA-256: {checksum}")


if __name__ == "__main__":
    main()
