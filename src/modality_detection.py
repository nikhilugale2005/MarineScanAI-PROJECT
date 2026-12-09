"""Supervised side-scan sonar versus underwater-camera modality detection."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

SONAR = "Sonar"
UNDERWATER_CAMERA = "Underwater camera"
UNKNOWN_MODALITY = "Unknown / Uncertain"
MODALITY_CLASSES = (SONAR, UNDERWATER_CAMERA)
MODALITY_CLASSIFIER_VERSION = "resnet18-modality-v1"
IMAGE_SIZE = 224


def build_modality_model(*, pretrained: bool = False) -> torch.nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, len(MODALITY_CLASSES))
    return model


def modality_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def load_modality_classifier(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, float, float]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Modality-classifier checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") != MODALITY_CLASSIFIER_VERSION:
        raise ValueError("Unsupported modality-classifier checkpoint architecture.")
    if tuple(checkpoint.get("classes", ())) != MODALITY_CLASSES:
        raise ValueError("Modality-classifier checkpoint has an unexpected class mapping.")
    model = build_modality_model()
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    confidence_threshold = float(checkpoint["confidence_threshold"])
    temperature = float(checkpoint["temperature"])
    if not 0.0 < confidence_threshold <= 1.0:
        raise ValueError("Modality-classifier confidence threshold must be in (0, 1].")
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("Modality-classifier temperature must be positive and finite.")
    return model, confidence_threshold, temperature


def classify_modality_scores(
    scores: list[float] | tuple[float, ...] | np.ndarray,
    *,
    confidence_threshold: float,
) -> dict[str, Any]:
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (len(MODALITY_CLASSES),):
        raise ValueError("Modality scores must contain one value per supported modality.")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("Modality scores must be finite and non-negative.")
    total = float(values.sum())
    if total <= 0:
        raise ValueError("Modality scores must have a positive sum.")
    values /= total
    best_index = int(values.argmax())
    confidence = float(values[best_index])
    predicted = (
        MODALITY_CLASSES[best_index]
        if confidence >= confidence_threshold
        else UNKNOWN_MODALITY
    )
    return {
        "predicted_modality": predicted,
        "modality_confidence": confidence,
        "modality_scores": {
            label: float(values[index])
            for index, label in enumerate(MODALITY_CLASSES)
        },
        "classification_status": "Classified" if predicted != UNKNOWN_MODALITY else "Uncertain",
    }


def classify_modality_batch(
    batch_scores: list[list[float]] | np.ndarray,
    *,
    confidence_threshold: float,
) -> list[dict[str, Any]]:
    scores = np.asarray(batch_scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != len(MODALITY_CLASSES):
        raise ValueError("A modality batch must have shape (image_count, class_count).")
    return [
        classify_modality_scores(row, confidence_threshold=confidence_threshold)
        for row in scores
    ]


def predict_image_modality(
    image: Image.Image,
    model: torch.nn.Module,
    device: torch.device,
    *,
    confidence_threshold: float,
    temperature: float,
) -> dict[str, Any]:
    if not 0.0 < temperature or not np.isfinite(temperature):
        raise ValueError("Modality-classifier temperature must be positive and finite.")
    tensor = modality_transform()(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor) / temperature
        scores = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return classify_modality_scores(scores, confidence_threshold=confidence_threshold)
