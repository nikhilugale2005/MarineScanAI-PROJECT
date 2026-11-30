import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image

from src.config import (
    AUTOENCODER_BATCH_SIZE,
    AUTOENCODER_CHECKPOINT_PATH,
    AUTOENCODER_EPOCHS,
    AUTOENCODER_LEARNING_RATE,
    TRAIN_IMAGE_DIR,
    VAL_IMAGE_DIR,
)
from src.inference import preprocess_autoencoder_image
from src.models.autoencoder import SonarAutoencoder


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SonarDataset(Dataset):
    def __init__(self, folder):
        self.files = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            self.files.extend(folder.rglob(ext))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            return preprocess_autoencoder_image(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the existing autoencoder architecture.")
    parser.add_argument(
        "--output",
        type=Path,
        default=AUTOENCODER_CHECKPOINT_PATH,
        help="New checkpoint output path; existing files are never overwritten.",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {args.output}")

    if not TRAIN_IMAGE_DIR.exists():
        raise FileNotFoundError(f"Training images not found: {TRAIN_IMAGE_DIR}")

    train_dataset = SonarDataset(TRAIN_IMAGE_DIR)

    if len(train_dataset) == 0:
        raise RuntimeError(f"No images found in {TRAIN_IMAGE_DIR}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=AUTOENCODER_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    val_loader = None
    if VAL_IMAGE_DIR.exists():
        val_dataset = SonarDataset(VAL_IMAGE_DIR)
        if len(val_dataset) > 0:
            val_loader = DataLoader(
                val_dataset,
                batch_size=AUTOENCODER_BATCH_SIZE,
                shuffle=False,
                num_workers=0,
                pin_memory=(DEVICE.type == "cuda"),
            )

    model = SonarAutoencoder().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=AUTOENCODER_LEARNING_RATE)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    checkpoint_path = args.output
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Epochs: {AUTOENCODER_EPOCHS}")

    for epoch in range(AUTOENCODER_EPOCHS):
        model.train()
        total_train_loss = 0.0

        for images in train_loader:
            images = images.to(DEVICE)

            optimizer.zero_grad()
            reconstructed = model(images)
            loss = criterion(reconstructed, images)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * images.size(0)

        train_loss = total_train_loss / len(train_dataset)

        val_loss = None
        if val_loader is not None:
            model.eval()
            total_val_loss = 0.0

            with torch.no_grad():
                for images in val_loader:
                    images = images.to(DEVICE)
                    reconstructed = model(images)
                    loss = criterion(reconstructed, images)
                    total_val_loss += loss.item() * images.size(0)

            val_loss = total_val_loss / len(val_loader.dataset)

        message = (
            f"Epoch {epoch + 1}/{AUTOENCODER_EPOCHS} | "
            f"Train loss: {train_loss:.6f}"
        )

        if val_loss is not None:
            message += f" | Validation loss: {val_loss:.6f}"

        print(message)

        # Save the model with the lowest validation loss.
        score = val_loss if val_loss is not None else train_loss
        if score < best_val_loss:
            best_val_loss = score
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")

    print("Autoencoder training completed.")
    print(f"Best checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()