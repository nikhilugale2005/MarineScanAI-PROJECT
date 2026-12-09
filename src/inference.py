from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import BinaryIO

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from ultralytics import YOLO

from src.config import AUTOENCODER_IMAGE_SIZE, MAX_IMAGE_PIXELS, SUPPORTED_IMAGE_SUFFIXES
from src.models.autoencoder import SonarAutoencoder


AUTOENCODER_TRANSFORM = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((AUTOENCODER_IMAGE_SIZE, AUTOENCODER_IMAGE_SIZE)),
        transforms.ToTensor(),
    ]
)


def first_existing(paths: list[Path] | tuple[Path, ...]) -> Path | None:
    return next((path for path in paths if path.is_file()), None)


def load_uploaded_image(upload: BinaryIO, filename: str | None = None) -> Image.Image:
    name = filename or getattr(upload, "name", "")
    suffix = Path(name).suffix.lower()
    if suffix and suffix not in SUPPORTED_IMAGE_SUFFIXES:
        supported = ", ".join(sorted(suffix.lstrip(".").upper() for suffix in SUPPORTED_IMAGE_SUFFIXES))
        raise ValueError(f"Unsupported image format '{suffix}'. Use {supported}.")

    if hasattr(upload, "getvalue"):
        data = upload.getvalue()
    else:
        data = upload.read()
    if not data:
        raise ValueError("The uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width <= 0 or image.height <= 0:
                raise ValueError("The uploaded image has invalid dimensions.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Image exceeds the {MAX_IMAGE_PIXELS:,}-pixel safety limit."
                )
            image.load()
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The uploaded file is not a readable image or is corrupted.") from exc


def preprocess_autoencoder_image(image: Image.Image) -> torch.Tensor:
    """Convert an image to a grayscale, normalized autoencoder input tensor."""
    return AUTOENCODER_TRANSFORM(image.convert("RGB"))


def preprocess_image(image: Image.Image, device: torch.device | str = "cpu") -> torch.Tensor:
    return preprocess_autoencoder_image(image).unsqueeze(0).to(device)


def load_threshold(path: Path) -> float:
    if not path.is_file():
        raise FileNotFoundError(f"Anomaly threshold file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Anomaly threshold file contains invalid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Anomaly threshold JSON must contain an object.")

    threshold = next(
        (payload[key] for key in ("percentile_95_mse", "threshold", "provisional_95th_percentile") if key in payload),
        None,
    )
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("Anomaly threshold JSON does not contain a numeric MSE threshold.")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Anomaly MSE threshold must be finite and non-negative.")
    return float(threshold)


def exceeds_threshold(mse: float, threshold: float) -> bool:
    if not math.isfinite(mse) or mse < 0:
        raise ValueError("Reconstruction MSE must be finite and non-negative.")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Anomaly MSE threshold must be finite and non-negative.")
    return mse > threshold


def load_autoencoder_model(
    checkpoint_path: Path,
    device: torch.device | str = "cpu",
) -> SonarAutoencoder:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Autoencoder checkpoint not found: {checkpoint_path}")

    model = SonarAutoencoder().to(device)
    state = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Unsupported autoencoder checkpoint format: {checkpoint_path}")
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise ValueError(f"Autoencoder checkpoint does not match the model architecture: {checkpoint_path}") from exc
    model.eval()
    return model


def load_yolo_model(checkpoint_path: Path) -> YOLO:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"YOLO checkpoint not found: {checkpoint_path}")
    return YOLO(str(checkpoint_path))


def reconstruct(
    model: SonarAutoencoder,
    image: Image.Image | torch.Tensor,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, float, torch.Tensor]:
    if isinstance(image, Image.Image):
        tensor = preprocess_image(image, device)
    else:
        tensor = image.unsqueeze(0) if image.ndim == 3 else image
        if tensor.ndim != 4:
            raise ValueError("Preprocessed autoencoder input must have three or four dimensions.")
        tensor = tensor.to(device)
    with torch.no_grad():
        reconstruction = model(tensor)
        if reconstruction.shape != tensor.shape:
            raise ValueError(
                f"Autoencoder output shape {tuple(reconstruction.shape)} does not match input shape {tuple(tensor.shape)}."
            )
        mse = float(F.mse_loss(reconstruction, tensor).item())
        error_map = (tensor - reconstruction).abs()
    return reconstruction, mse, error_map
