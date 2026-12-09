"""Modality-specific model routing for inspection batches."""
from __future__ import annotations

from src.modality_detection import SONAR, UNDERWATER_CAMERA, UNKNOWN_MODALITY

IMAGE_MODALITIES = ("Not selected", SONAR, UNDERWATER_CAMERA, UNKNOWN_MODALITY)

SONAR_MODELS = ("sonar_yolo", "autoencoder")
CAMERA_MODELS = ("camera_yolo", "deeplabv3", "resnet18", "efficientnet_b0")
ALL_BATCH_MODELS = SONAR_MODELS + CAMERA_MODELS


def models_for_modality(modality: str) -> tuple[str, ...]:
    if modality == SONAR:
        return SONAR_MODELS
    if modality == UNDERWATER_CAMERA:
        return CAMERA_MODELS
    if modality in {"Not selected", UNKNOWN_MODALITY}:
        return ()
    raise ValueError(f"Unsupported image modality: {modality}")


def validate_selected_models(modality: str, selected_models: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    compatible = models_for_modality(modality)
    if not compatible:
        raise ValueError("Confirm Sonar or Underwater camera before selecting models.")
    selected = tuple(selected_models)
    if len(set(selected)) != len(selected):
        raise ValueError("Selected models must not contain duplicates.")
    incompatible = set(selected).difference(compatible)
    if incompatible:
        raise ValueError(
            f"Selected models are incompatible with {modality}: {', '.join(sorted(incompatible))}."
        )
    if not selected:
        raise ValueError("Select at least one compatible model before processing.")
    return selected


def apply_modality_choice(record: dict, chosen_modality: str) -> None:
    if chosen_modality not in {SONAR, UNDERWATER_CAMERA, UNKNOWN_MODALITY}:
        raise ValueError("Choose Sonar, Underwater camera, or Unknown / Uncertain.")
    if chosen_modality == record.get("modality"):
        return
    predicted = record.get("predicted_modality", UNKNOWN_MODALITY)
    record["modality"] = chosen_modality
    record["modality_override"] = chosen_modality != predicted
    record["selected_models"] = list(models_for_modality(chosen_modality))
