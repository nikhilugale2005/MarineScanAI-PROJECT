from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import (
    AUTOENCODER_CHECKPOINT_PATH,
    AUTOENCODER_RESULTS_DIR,
    TEST_IMAGE_DIR,
)
from src.inference import load_autoencoder_model, preprocess_autoencoder_image
from ui.theme import ERROR_CMAP


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_image(image_path: Path, output_dir: Path) -> Path:
    model = load_autoencoder_model(AUTOENCODER_CHECKPOINT_PATH, DEVICE)

    with Image.open(image_path) as image:
        original = preprocess_autoencoder_image(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        reconstructed = model(original)
        error = F.mse_loss(reconstructed, original).item()

    original_image = original[0, 0].cpu().numpy()
    reconstructed_image = reconstructed[0, 0].cpu().numpy()

    output_path = output_dir / f"{Path(image_path).stem}_comparison.png"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing visualization: {output_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(original_image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")

    axes[1].imshow(reconstructed_image, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Reconstruction")

    axes[2].imshow(
        abs(original_image - reconstructed_image),
        cmap=ERROR_CMAP,
        vmin=0,
    )
    axes[2].set_title("Absolute Reconstruction Error")

    for axis in axes:
        axis.axis("off")

    fig.suptitle(f"Reconstruction MSE: {error:.6f}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"Reconstruction MSE: {error:.6f}")
    print(f"Comparison saved to: {output_path}")
    return output_path


def main() -> None:
    test_image = next(
        (path for path in TEST_IMAGE_DIR.glob("wreckR_ship-410*") if path.is_file()),
        None,
    )

    if not AUTOENCODER_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Model not found: {AUTOENCODER_CHECKPOINT_PATH}")

    if test_image is None:
        raise FileNotFoundError(f"Benchmark image not found in {TEST_IMAGE_DIR}")

    output_dir = AUTOENCODER_RESULTS_DIR / "evaluations" / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    evaluate_image(test_image, output_dir)


if __name__ == "__main__":
    main()
