"""Train and evaluate DeepLabV3+ semantic segmentation on SeaClear camera imagery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from src.camera_data import (
    CAMERA_SEG_CLASSES,
    SEG_IGNORE_INDEX,
    SeaClearSegmentationDataset,
)
from src.config import EVALUATIONS_ROOT, ROOT_DIR


def _build_deeplab(num_classes: int, *, pretrained_backbone: bool = True) -> nn.Module:
    weights_backbone = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained_backbone else None
    return models.segmentation.deeplabv3_mobilenet_v3_large(
        weights=None,
        weights_backbone=weights_backbone,
        num_classes=num_classes,
    )


def _evaluate_segmentation(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict[str, Any]:
    model.eval()
    hist = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            logits = model(images)["out"]
            preds = logits.argmax(dim=1).cpu().numpy()
            truth = masks.numpy()
            valid = truth != SEG_IGNORE_INDEX
            t_flat = truth[valid]
            p_flat = preds[valid]
            idx = num_classes * t_flat + p_flat
            hist += np.bincount(idx, minlength=num_classes * num_classes).reshape(
                num_classes, num_classes
            )

    per_class: dict[str, dict[str, float]] = {}
    ious: list[float] = []
    dices: list[float] = []
    for cid, name in enumerate(CAMERA_SEG_CLASSES):
        tp = int(hist[cid, cid])
        fp = int(hist[:, cid].sum() - tp)
        fn = int(hist[cid, :].sum() - tp)
        union = tp + fp + fn
        denom = 2 * tp + fp + fn
        iou = tp / union if union > 0 else 0.0
        dice = (2 * tp / denom) if denom > 0 else 0.0
        per_class[name] = {"iou": float(iou), "dice": float(dice), "pixels": int(tp + fn)}
        if (tp + fn) > 0:
            ious.append(iou)
            dices.append(dice)

    return {
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "mean_dice": float(np.mean(dices)) if dices else 0.0,
        "per_class": per_class,
    }


def train_and_evaluate(
    *,
    epochs: int,
    batch_size: int,
    max_train_images: int,
    max_eval_images: int,
    learning_rate: float,
    pretrained_backbone: bool,
    output_checkpoint: Path,
    output_eval: Path,
    seed: int = 42,
) -> dict[str, Any]:
    if output_checkpoint.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {output_checkpoint}")
    if output_eval.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation JSON: {output_eval}")

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = SeaClearSegmentationDataset("train", max_images=max_train_images, seed=seed)
    val_ds = SeaClearSegmentationDataset("val", max_images=max_eval_images, seed=seed)
    test_ds = SeaClearSegmentationDataset("test", max_images=max_eval_images, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = _build_deeplab(len(CAMERA_SEG_CLASSES), pretrained_backbone=pretrained_backbone).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=SEG_IGNORE_INDEX)

    best_val_iou = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    print(
        f"[DeepLabV3+] Device={device} | train_imgs={len(train_ds)} | "
        f"val_imgs={len(val_ds)} | test_imgs={len(test_ds)}"
    )
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        steps = 0
        for images, masks in train_loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            masks = masks.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images)["out"], masks)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        mean_loss = total_loss / max(1, steps)
        val_metrics = _evaluate_segmentation(model, val_loader, device, len(CAMERA_SEG_CLASSES))
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": mean_loss,
                "val_mean_iou": val_metrics["mean_iou"],
                "val_mean_dice": val_metrics["mean_dice"],
            }
        )
        print(
            f"  Epoch {epoch + 1}/{epochs} | loss={mean_loss:.4f} | "
            f"val_mIoU={val_metrics['mean_iou']:.4f} | val_Dice={val_metrics['mean_dice']:.4f}"
        )
        if val_metrics["mean_iou"] > best_val_iou:
            best_val_iou = val_metrics["mean_iou"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)
    final_val = _evaluate_segmentation(model, val_loader, device, len(CAMERA_SEG_CLASSES))
    final_test = _evaluate_segmentation(model, test_loader, device, len(CAMERA_SEG_CLASSES))

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "deeplabv3_mobilenet_v3_large",
            "classes": list(CAMERA_SEG_CLASSES),
            "target_size": [288, 512],
            "model_state": best_state,
        },
        output_checkpoint,
    )
    report = {
        "architecture": "DeepLabV3+ (MobileNetV3-Large)",
        "dataset": "SeaClear Marine Debris Dataset (location-disjoint camera masks)",
        "classes": list(CAMERA_SEG_CLASSES),
        "epochs": epochs,
        "train_images": len(train_ds),
        "history": history,
        "val_metrics_lokrum_jakljan": final_val,
        "test_metrics_marseille": final_test,
        "checkpoint": str(output_checkpoint),
    }
    output_eval.parent.mkdir(parents=True, exist_ok=True)
    output_eval.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[DeepLabV3+] Saved checkpoint={output_checkpoint} | eval={output_eval}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DeepLabV3+ on SeaClear camera masks.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-train-images", type=int, default=1200)
    parser.add_argument("--max-eval-images", type=int, default=400)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--eval-output", type=Path, default=None)
    args = parser.parse_args()

    ckpt = args.output or (ROOT_DIR / "models" / "camera_deeplabv3.pth")
    eval_path = args.eval_output or (EVALUATIONS_ROOT / "camera_deeplabv3_eval.json")
    train_and_evaluate(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train_images=args.max_train_images,
        max_eval_images=args.max_eval_images,
        learning_rate=args.lr,
        pretrained_backbone=not args.no_pretrained,
        output_checkpoint=ckpt,
        output_eval=eval_path,
    )


if __name__ == "__main__":
    main()
