from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import (
    AI4SHIPWRECKS_ROOT,
    SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH,
)
from src.models.unet import UNet
from src.segmentation import (
    SEGMENTATION_ARCHITECTURE,
    AI4ShipwrecksTileDataset,
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Value must be at least 1.")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a binary U-Net on the original AI4Shipwrecks training split."
    )
    parser.add_argument("--dataset-root", type=Path, default=AI4SHIPWRECKS_ROOT)
    parser.add_argument("--output", type=Path, default=SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH)
    parser.add_argument("--epochs", type=positive_int, default=20)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--tile-size", type=positive_int, default=256)
    parser.add_argument("--base-channels", type=positive_int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def _training_device(selection: str) -> torch.device:
    if selection == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this Python environment.")
    if selection == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(selection)


def _dice_loss(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    dimensions = (1, 2, 3)
    intersection = (probabilities * masks).sum(dim=dimensions)
    denominator = probabilities.sum(dim=dimensions) + masks.sum(dim=dimensions)
    return (1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)).mean()


def main() -> None:
    args = parse_args()
    if args.tile_size < 32 or args.tile_size % 16:
        raise ValueError("--tile-size must be at least 32 and divisible by 16.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("--learning-rate must be finite and positive.")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {args.output}")

    device = _training_device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    dataset = AI4ShipwrecksTileDataset(
        args.dataset_root,
        split="train",
        tile_size=args.tile_size,
        training=True,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = UNet(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    epoch_losses = []

    print(f"Device: {device}")
    print(f"Training images: {len(dataset)}")
    print(
        f"Excluded images below {args.tile_size} pixels on either side: "
        f"{len(dataset.excluded_undersized)}"
    )
    print("Validation: not run; the official test split is reserved for final evaluation.")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, masks in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            masks = masks.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.binary_cross_entropy_with_logits(logits, masks) + _dice_loss(
                logits,
                masks,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}.")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * images.shape[0]
        mean_loss = total_loss / len(dataset)
        epoch_losses.append(mean_loss)
        print(f"Epoch {epoch + 1}/{args.epochs} | Training loss: {mean_loss:.6f}")

    checkpoint = {
        "architecture": SEGMENTATION_ARCHITECTURE,
        "model_state": model.cpu().state_dict(),
        "metadata": {
            "base_channels": args.base_channels,
            "input_channels": 1,
            "output_channels": 1,
            "tile_size": args.tile_size,
            "training_split": "train",
            "training_images": len(dataset),
            "excluded_undersized_images": dataset.excluded_undersized,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "training_loss": epoch_losses,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {args.output}")
    torch.save(checkpoint, args.output)
    print(f"Saved checkpoint: {args.output}")


if __name__ == "__main__":
    main()
