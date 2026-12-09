"""Train and evaluate ResNet18 / EfficientNet-B0 baselines on SeaClear camera crops."""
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
    CAMERA_CLASSIFIER_CLASSES,
    SeaClearCropDataset,
)
from src.config import EVALUATIONS_ROOT, ROOT_DIR


def _build_classifier(arch: str, num_classes: int, *, pretrained: bool = True) -> nn.Module:
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {arch!r}")


def _evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict[str, Any]:
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            truth = labels.numpy()
            for t, p in zip(truth, preds):
                cm[int(t), int(p)] += 1

    total = int(cm.sum())
    acc = float(np.trace(cm) / total) if total else 0.0
    per_class: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []
    for idx, name in enumerate(CAMERA_CLASSIFIER_CLASSES):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {
            "support": support,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
        }
        if support > 0:
            f1_scores.append(f1)

    return {
        "samples": total,
        "accuracy": acc,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def train_and_evaluate(
    *,
    arch: str,
    epochs: int,
    batch_size: int,
    max_train_crops: int,
    max_eval_crops: int,
    learning_rate: float,
    pretrained: bool,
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
    train_ds = SeaClearCropDataset("train", max_samples=max_train_crops, seed=seed)
    val_ds = SeaClearCropDataset("val", max_samples=max_eval_crops, seed=seed)
    test_ds = SeaClearCropDataset("test", max_samples=max_eval_crops, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Inverse frequency class weights to counter heavy animal/debris dominance
    counts = np.array(
        [max(1, train_ds.class_counts.get(i, 1)) for i in range(len(CAMERA_CLASSIFIER_CLASSES))],
        dtype=np.float32,
    )
    weights = torch.tensor(counts.sum() / (len(counts) * counts), device=device)

    model = _build_classifier(arch, len(CAMERA_CLASSIFIER_CLASSES), pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=weights)

    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    print(
        f"[{arch}] Device={device} | train_crops={len(train_ds)} | "
        f"val_crops={len(val_ds)} | test_crops={len(test_ds)}"
    )
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * images.size(0)
        mean_loss = total_loss / len(train_ds)
        val_metrics = _evaluate_classifier(model, val_loader, device, len(CAMERA_CLASSIFIER_CLASSES))
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": mean_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )
        print(
            f"  Epoch {epoch + 1}/{epochs} | loss={mean_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}"
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)
    final_val = _evaluate_classifier(model, val_loader, device, len(CAMERA_CLASSIFIER_CLASSES))
    final_test = _evaluate_classifier(model, test_loader, device, len(CAMERA_CLASSIFIER_CLASSES))

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": arch,
            "classes": list(CAMERA_CLASSIFIER_CLASSES),
            "model_state": best_state,
        },
        output_checkpoint,
    )

    report = {
        "architecture": arch,
        "dataset": "SeaClear Marine Debris Dataset (location-disjoint crops)",
        "classes": list(CAMERA_CLASSIFIER_CLASSES),
        "epochs": epochs,
        "pretrained": pretrained,
        "train_samples": len(train_ds),
        "history": history,
        "val_metrics_lokrum_jakljan": final_val,
        "test_metrics_marseille": final_test,
        "checkpoint": str(output_checkpoint),
        "note": "Marseille test split contains debris and rov labels only; Lokrum+Jakljan val evaluates all 4 classes.",
    }
    output_eval.parent.mkdir(parents=True, exist_ok=True)
    output_eval.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[{arch}] Saved checkpoint={output_checkpoint} | eval={output_eval}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SeaClear camera classifier baseline.")
    parser.add_argument("--arch", choices=("resnet18", "efficientnet_b0"), default="resnet18")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-train-crops", type=int, default=6000)
    parser.add_argument("--max-eval-crops", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--eval-output", type=Path, default=None)
    args = parser.parse_args()

    ckpt = args.output or (ROOT_DIR / "models" / f"camera_{args.arch}.pth")
    eval_path = args.eval_output or (EVALUATIONS_ROOT / f"camera_{args.arch}_eval.json")
    train_and_evaluate(
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train_crops=args.max_train_crops,
        max_eval_crops=args.max_eval_crops,
        learning_rate=args.lr,
        pretrained=not args.no_pretrained,
        output_checkpoint=ckpt,
        output_eval=eval_path,
    )


if __name__ == "__main__":
    main()
