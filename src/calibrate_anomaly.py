import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import (
    ANOMALY_THRESHOLD_PATH,
    ANOMALY_THRESHOLD_PERCENTILE,
    AUTOENCODER_CHECKPOINT_PATH,
    VAL_IMAGE_DIR,
)
from src.inference import load_autoencoder_model, preprocess_autoencoder_image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate a provisional autoencoder MSE threshold.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="New JSON output path; defaults to a timestamped sibling of the current threshold.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=AUTOENCODER_CHECKPOINT_PATH,
        help="Autoencoder checkpoint to calibrate; its SHA-256 is saved with the threshold.",
    )
    args = parser.parse_args()
    output_path = args.output or ANOMALY_THRESHOLD_PATH.with_name(
        f"anomaly_threshold_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing threshold file: {output_path}")

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Model not found: {args.checkpoint}")

    if not VAL_IMAGE_DIR.exists():
        raise FileNotFoundError(f"Validation images not found: {VAL_IMAGE_DIR}")

    model = load_autoencoder_model(args.checkpoint, DEVICE)

    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
        image_paths.extend(VAL_IMAGE_DIR.glob(ext))

    if not image_paths:
        raise RuntimeError(f"No images found in {VAL_IMAGE_DIR}")

    errors = []

    with torch.no_grad():
        for path in image_paths:
            try:
                with Image.open(path) as image:
                    tensor = preprocess_autoencoder_image(image).unsqueeze(0)
            except Exception as exc:
                print(f"Skipping {path.name}: {exc}")
                continue

            tensor = tensor.to(DEVICE)
            reconstruction = model(tensor)
            error = F.mse_loss(reconstruction, tensor).item()
            errors.append(error)

    if not errors:
        raise RuntimeError("No images could be evaluated.")

    scores = np.asarray(errors)

    # Provisional threshold based on the 95th percentile.
    threshold = float(np.percentile(scores, ANOMALY_THRESHOLD_PERCENTILE))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "validation_images_evaluated": int(len(scores)),
        "mean_mse": float(np.mean(scores)),
        "median_mse": float(np.median(scores)),
        "percentile_95_mse": threshold,
        "percentile_99_mse": float(np.percentile(scores, 99)),
        "threshold_percentile": ANOMALY_THRESHOLD_PERCENTILE,
        "threshold_split": "val",
        "threshold_type": f"provisional_{ANOMALY_THRESHOLD_PERCENTILE}th_percentile",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
    }

    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(json.dumps(results, indent=2))
    print(f"\nSaved threshold statistics to: {output_path}")


if __name__ == "__main__":
    main()
