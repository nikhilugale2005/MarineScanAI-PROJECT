from __future__ import annotations

from collections.abc import Callable
import hashlib
import io
import math
import os
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterable

from src.config import (
    BATCH_CHUNK_SIZE as DEFAULT_BATCH_CHUNK_SIZE,
    MAX_BATCH_EXPANDED_BYTES as DEFAULT_MAX_TOTAL_BYTES,
    MAX_BATCH_IMAGE_BYTES as DEFAULT_MAX_IMAGE_BYTES,
    MAX_BATCH_IMAGES as DEFAULT_MAX_IMAGES,
    MAX_BATCH_UPLOAD_BYTES as DEFAULT_MAX_UPLOAD_BYTES,
    LOW_CONFIDENCE_CUTOFF,
    SUPPORTED_IMAGE_SUFFIXES,
    UPLOAD_CHUNK_BYTES as CHUNK_SIZE,
)

HIGH_CONFIDENCE_CUTOFF = 0.75


def _chunks(source: BinaryIO):
    while True:
        chunk = source.read(CHUNK_SIZE)
        if not chunk:
            break
        yield chunk


def _safe_archive_member(name: str) -> bool:
    normalized = name.replace("\\", "/")
    member = PurePosixPath(normalized)
    return (
        not member.is_absolute()
        and ".." not in member.parts
        and not normalized.startswith("/")
        and not (member.parts and ":" in member.parts[0])
    )


def stage_uploads(
    uploads: Iterable[tuple[str, bytes]],
    destination: Path,
    *,
    max_images: int = DEFAULT_MAX_IMAGES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> dict:
    """Stage direct image uploads and ZIP contents using generated on-disk names."""
    destination.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    errors: list[str] = []
    duplicates: list[str] = []
    hashes: set[str] = set()
    staged_paths: list[Path] = []
    candidate_count = 0
    expanded_bytes = 0
    uploaded_bytes = 0

    def stage_one(display_name: str, source: BinaryIO, declared_size: int | None = None) -> None:
        nonlocal candidate_count, expanded_bytes
        suffix = Path(display_name.replace("\\", "/")).suffix.lower()
        if suffix not in SUPPORTED_IMAGE_SUFFIXES:
            errors.append(f"Skipped unsupported file: {display_name}")
            return
        candidate_count += 1
        if candidate_count > max_images:
            raise ValueError(f"Batch contains more than the {max_images:,}-image limit.")
        if declared_size is not None and declared_size > max_image_bytes:
            errors.append(f"Skipped oversized image ({display_name}): exceeds {max_image_bytes // (1024 * 1024)} MiB.")
            return
        if declared_size is not None and expanded_bytes + declared_size > max_total_bytes:
            raise ValueError(f"Batch exceeds the {max_total_bytes // (1024 * 1024)} MiB expanded-size limit.")

        temp_path = destination / f".{uuid.uuid4().hex}.part"
        digest = hashlib.sha256()
        size = 0
        try:
            with temp_path.open("wb") as target:
                for chunk in _chunks(source):
                    size += len(chunk)
                    if size > max_image_bytes:
                        errors.append(
                            f"Skipped oversized image ({display_name}): exceeds {max_image_bytes // (1024 * 1024)} MiB."
                        )
                        return
                    if expanded_bytes + size > max_total_bytes:
                        raise ValueError(
                            f"Batch exceeds the {max_total_bytes // (1024 * 1024)} MiB expanded-size limit."
                        )
                    digest.update(chunk)
                    target.write(chunk)
            if declared_size is not None and size != declared_size:
                errors.append(f"Skipped incomplete archive entry: {display_name}")
                return
            if size == 0:
                errors.append(f"Skipped empty file: {display_name}")
                return
            expanded_bytes += size
            content_hash = digest.hexdigest()
            if content_hash in hashes:
                duplicates.append(display_name)
                return
            hashes.add(content_hash)
            final_path = destination / f"{uuid.uuid4().hex}{suffix}"
            os.replace(temp_path, final_path)
            staged_paths.append(final_path)
            items.append(
                {
                    "filename": display_name,
                    "path": str(final_path),
                    "size_bytes": size,
                    "sha256": content_hash,
                }
            )
        finally:
            temp_path.unlink(missing_ok=True)

    try:
        for upload_name, upload_data in uploads:
            uploaded_bytes += len(upload_data)
            if uploaded_bytes > max_upload_bytes:
                raise ValueError(f"Uploaded files exceed the {max_upload_bytes // (1024 * 1024)} MiB upload limit.")
            if Path(upload_name).suffix.lower() != ".zip":
                stage_one(upload_name, io.BytesIO(upload_data), len(upload_data))
                continue

            try:
                with zipfile.ZipFile(io.BytesIO(upload_data)) as archive:
                    for info in archive.infolist():
                        if info.is_dir():
                            continue
                        if not _safe_archive_member(info.filename):
                            errors.append(f"Skipped unsafe ZIP path: {info.filename}")
                            continue
                        suffix = Path(info.filename.replace("\\", "/")).suffix.lower()
                        if suffix not in SUPPORTED_IMAGE_SUFFIXES:
                            errors.append(f"Skipped unsupported ZIP entry: {info.filename}")
                            continue
                        if info.file_size > max_image_bytes:
                            candidate_count += 1
                            if candidate_count > max_images:
                                raise ValueError(f"Batch contains more than the {max_images:,}-image limit.")
                            errors.append(
                                f"Skipped oversized image ({info.filename}): exceeds {max_image_bytes // (1024 * 1024)} MiB."
                            )
                            continue
                        with archive.open(info, "r") as source:
                            stage_one(f"{Path(upload_name).name} :: {info.filename}", source, info.file_size)
            except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
                errors.append(f"Could not read ZIP upload '{upload_name}': {exc}")

        if not items:
            raise ValueError("No readable supported images were found in the upload.")
    except Exception:
        for path in staged_paths:
            path.unlink(missing_ok=True)
        raise
    return {
        "items": items,
        "errors": errors,
        "duplicates": duplicates,
        "image_count": len(items),
        "expanded_bytes": expanded_bytes,
        "uploaded_bytes": uploaded_bytes,
    }


def process_all_pending(
    batch: dict,
    process_chunk: Callable[[int], None],
    *,
    chunk_size: int = DEFAULT_BATCH_CHUNK_SIZE,
) -> None:
    """Keep processing pending records in chunks until the batch is complete."""
    if chunk_size < 1:
        raise ValueError("Batch processing chunk size must be at least one.")

    while True:
        pending_count = sum(record["processing_status"] == "Pending" for record in batch["records"])
        if pending_count == 0:
            return

        process_chunk(min(chunk_size, pending_count))
        remaining_count = sum(record["processing_status"] == "Pending" for record in batch["records"])
        if remaining_count >= pending_count:
            raise RuntimeError("Batch processing made no progress; remaining images were not processed.")


def review_category(
    detection_count: int,
    mse: float | None,
    threshold: float | None,
    confidence_scores: list[float],
    *,
    yolo_error: str | None = None,
    autoencoder_error: str | None = None,
    low_confidence_cutoff: float = LOW_CONFIDENCE_CUTOFF,
) -> tuple[str, list[str]]:
    """Return a transparent, rule-based review category and its trigger reasons."""
    reasons: list[str] = []
    if yolo_error or autoencoder_error:
        failures = []
        if yolo_error:
            failures.append("YOLO inference failed")
        if autoencoder_error:
            failures.append("autoencoder inference failed")
        return "Processing Failed", failures
    if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
        return "Processing Failed", ["The provisional MSE threshold is invalid."]
    if mse is not None and (not math.isfinite(mse) or mse < 0):
        return "Processing Failed", ["Autoencoder returned an invalid reconstruction MSE."]
    if any(not math.isfinite(score) or score < 0 or score > 1 for score in confidence_scores):
        return "Processing Failed", ["YOLO returned an invalid detection confidence."]
    if detection_count < 0:
        return "Processing Failed", ["YOLO returned an invalid detection count."]

    if detection_count == 0:
        reasons.append("No objects were detected at the selected confidence threshold.")
    low_confidence_scores = [
        score for score in confidence_scores if score < low_confidence_cutoff
    ]
    if low_confidence_scores:
        score_details = ", ".join(f"{score:.4f}" for score in low_confidence_scores)
        reasons.append(
            f"{len(low_confidence_scores)} detection(s) have confidence below "
            f"{low_confidence_cutoff:.2f}: {score_details}."
        )
    exceeds = threshold is not None and mse is not None and mse > threshold
    if exceeds and mse is not None and threshold is not None:
        reasons.append(
            f"Reconstruction MSE ({mse:.10f}) exceeds the provisional review "
            f"threshold ({threshold:.10f})."
        )
    if threshold is None:
        reasons.append("The provisional MSE threshold is unavailable, so this trigger was not evaluated.")

    if detection_count > 0 and exceeds:
        return "Review First", reasons
    if reasons:
        return "Review", reasons
    return "No Model Flag", [
        "No configured review trigger was raised; this is not a safety conclusion."
    ]


def inspection_priority_signals(
    detection_count: int,
    mse: float | None,
    threshold: float | None,
    confidence_scores: list[float],
    *,
    processing_status: str,
    low_confidence_cutoff: float = LOW_CONFIDENCE_CUTOFF,
    high_confidence_cutoff: float = HIGH_CONFIDENCE_CUTOFF,
) -> tuple[str, str, str]:
    """Classify model signals and assign a human-review priority."""
    if processing_status != "Processed":
        return "Unavailable", "Unavailable", "High"
    if detection_count < 0 or any(
        not math.isfinite(score) or score < 0 or score > 1 for score in confidence_scores
    ):
        return "Unavailable", "Unavailable", "High"

    if detection_count == 0:
        yolo_signal = "No detection"
    elif any(score < low_confidence_cutoff for score in confidence_scores):
        yolo_signal = "Low confidence"
    elif confidence_scores and all(score >= high_confidence_cutoff for score in confidence_scores):
        yolo_signal = "High confidence"
    else:
        yolo_signal = "Medium confidence"

    if (
        threshold is None
        or not math.isfinite(threshold)
        or threshold < 0
        or mse is None
        or not math.isfinite(mse)
        or mse < 0
    ):
        return yolo_signal, "Unavailable", "High"

    if mse > threshold:
        return yolo_signal, "High error", "High"
    if mse >= threshold * 0.5:
        return yolo_signal, "Medium error", "Medium"
    if yolo_signal == "High confidence":
        return yolo_signal, "Normal error", "Low"
    return yolo_signal, "Normal error", "Medium"
