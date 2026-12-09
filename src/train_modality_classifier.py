"""Train and evaluate the separate sonar/camera modality classifier."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.camera_data import load_seaclear_index
from src.config import (
    ROOT_DIR,
    TEST_IMAGE_DIR,
    TRAIN_IMAGE_DIR,
    VAL_IMAGE_DIR,
)
from src.modality_detection import (
    MODALITY_CLASSES,
    MODALITY_CLASSIFIER_VERSION,
    SONAR,
    UNDERWATER_CAMERA,
    build_modality_model,
    modality_transform,
)

DEFAULT_CHECKPOINT = ROOT_DIR / "models" / "modality_classifier.pth"
DEFAULT_REPORT = ROOT_DIR / "results" / "evaluations" / "modality_classifier_eval.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MIN_CONFIDENCE_THRESHOLD = 0.55


class ModalityImageDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        samples: list[tuple[Path, int]],
        transform: transforms.Compose,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def build_split_samples() -> dict[str, list[tuple[Path, int]]]:
    seaclear_splits, _, _ = load_seaclear_index()
    sonar_dirs = {
        "train": TRAIN_IMAGE_DIR,
        "val": VAL_IMAGE_DIR,
        "test": TEST_IMAGE_DIR,
    }
    samples: dict[str, list[tuple[Path, int]]] = defaultdict(list)
    class_ids = {name: index for index, name in enumerate(MODALITY_CLASSES)}
    for split, image_dir in sonar_dirs.items():
        if not image_dir.is_dir():
            raise FileNotFoundError(f"DRISHTI {split} image directory not found: {image_dir}")
        samples[split].extend(
            (path, class_ids[SONAR])
            for path in sorted(image_dir.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    camera_root = ROOT_DIR / "datasets" / "Seaclear Marine Debris Dataset"
    for split, entries in seaclear_splits.items():
        for entry in entries:
            path = camera_root / entry["relative_path"]
            if not path.is_file():
                raise FileNotFoundError(f"SeaClear {split} image is missing: {path}")
            samples[split].append((path, class_ids[UNDERWATER_CAMERA]))
    for split, values in samples.items():
        if not values:
            raise ValueError(f"No modality-classifier samples were found in split {split!r}.")
        random.Random(42).shuffle(values)
    return dict(samples)


def build_seaclear2_external_samples() -> list[tuple[Path, int]]:
    root = ROOT_DIR / "datasets" / "sc2_marseilles_udod" / "sc2_marseilles_udod"
    class_ids = {name: index for index, name in enumerate(MODALITY_CLASSES)}
    samples = []
    for folder, modality in (
        ("sonar_images", SONAR),
        ("camera_images", UNDERWATER_CAMERA),
    ):
        image_dir = root / folder
        if not image_dir.is_dir():
            raise FileNotFoundError(f"SeaClear2.0 modality directory not found: {image_dir}")
        samples.extend(
            (path, class_ids[modality])
            for path in sorted(image_dir.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    if not samples:
        raise ValueError("No SeaClear2.0 external modality samples were found.")
    return samples


def training_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.2,
                        contrast=0.2,
                        saturation=0.2,
                        hue=0.03,
                    )
                ],
                p=0.5,
            ),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def evaluate_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    confidence_threshold: float,
) -> dict[str, Any]:
    probabilities = torch.softmax(logits, dim=1)
    confidences, predicted = probabilities.max(dim=1)
    accepted = confidences >= confidence_threshold
    confusion = torch.zeros((len(MODALITY_CLASSES), len(MODALITY_CLASSES)), dtype=torch.int64)
    for truth, guess in zip(labels.tolist(), predicted.tolist()):
        confusion[truth, guess] += 1
    class_metrics = {}
    for index, name in enumerate(MODALITY_CLASSES):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum()) - true_positive
        false_negative = int(confusion[index, :].sum()) - true_positive
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        class_metrics[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(confusion[index, :].sum()),
        }
    count = int(labels.numel())
    accepted_count = int(accepted.sum())
    correct = predicted.eq(labels)
    return {
        "sample_count": count,
        "accuracy": float(correct.float().mean()),
        "confusion_matrix": confusion.tolist(),
        "per_class": class_metrics,
        "abstention": {
            "confidence_threshold": confidence_threshold,
            "accepted_count": accepted_count,
            "coverage": accepted_count / count if count else 0.0,
            "accepted_accuracy": (
                float(correct[accepted].float().mean()) if accepted_count else None
            ),
            "uncertain_count": count - accepted_count,
        },
    }


def calibrate_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    temperature_parameter = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [temperature_parameter],
        lr=0.05,
        max_iter=50,
    )
    criterion = torch.nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = temperature_parameter.exp().clamp(0.05, 20.0)
        loss = criterion(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temperature_parameter.detach().exp().clamp(0.05, 20.0))


def select_confidence_threshold(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    minimum_accepted_accuracy: float = 0.98,
) -> tuple[float, dict[str, Any]]:
    probabilities = torch.softmax(logits, dim=1)
    confidences, predictions = probabilities.max(dim=1)
    correct = predictions.eq(labels)
    chosen_threshold = 1.0
    for threshold in np.linspace(MIN_CONFIDENCE_THRESHOLD, 0.999, 450):
        accepted = confidences >= float(threshold)
        if accepted.any() and float(correct[accepted].float().mean()) >= minimum_accepted_accuracy:
            chosen_threshold = float(threshold)
            break
    return chosen_threshold, evaluate_logits(
        logits,
        labels,
        confidence_threshold=chosen_threshold,
    )


def infer_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_list = []
    labels_list = []
    with torch.inference_mode():
        for images, labels in loader:
            logits_list.append(model(images.to(device)).cpu())
            labels_list.append(labels.cpu())
    return torch.cat(logits_list), torch.cat(labels_list)


def evaluate_checkpoint(
    *,
    checkpoint_path: Path,
    report_path: Path,
    batch_size: int,
    workers: int,
) -> dict[str, Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Modality checkpoint not found: {checkpoint_path}")
    if not report_path.is_file():
        raise FileNotFoundError(f"Modality training report not found: {report_path}")
    if batch_size < 1 or workers < 0:
        raise ValueError("Batch size must be positive and worker count cannot be negative.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if (
        checkpoint.get("architecture") != MODALITY_CLASSIFIER_VERSION
        or tuple(checkpoint.get("classes", ())) != MODALITY_CLASSES
    ):
        raise ValueError("The checkpoint architecture or class mapping is incompatible.")
    model = build_modality_model().to(device)
    model.load_state_dict(checkpoint["model_state"])
    samples = build_split_samples()
    evaluation_transform = modality_transform()

    def loader(values: list[tuple[Path, int]]) -> DataLoader:
        return DataLoader(
            ModalityImageDataset(values, evaluation_transform),
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=device.type == "cuda",
        )

    validation_logits, validation_labels = infer_logits(
        model, loader(samples["val"]), device
    )
    temperature = float(checkpoint["temperature"])
    confidence_threshold, validation_report = select_confidence_threshold(
        validation_logits / temperature,
        validation_labels,
    )
    test_logits, test_labels = infer_logits(model, loader(samples["test"]), device)
    test_report = evaluate_logits(
        test_logits / temperature,
        test_labels,
        confidence_threshold=confidence_threshold,
    )
    external_report = evaluate_logits(
        *infer_logits(model, loader(build_seaclear2_external_samples()), device),
        confidence_threshold=confidence_threshold,
    )

    checkpoint["confidence_threshold"] = confidence_threshold
    torch.save(checkpoint, checkpoint_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.update(
        {
            "evaluation_updated_at": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "confidence_threshold": confidence_threshold,
            "validation": validation_report,
            "test": test_report,
            "external_test": {
                "dataset": "SeaClear2.0 paired camera and side-scan sonar imagery",
                "split": "all audited image files; excluded from training and threshold calibration",
                **external_report,
            },
        }
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Confidence threshold: {confidence_threshold:.4f}; "
        f"validation/test/external accuracy: "
        f"{validation_report['accuracy']:.4f}/"
        f"{test_report['accuracy']:.4f}/"
        f"{external_report['accuracy']:.4f}"
    )
    return report


def train(
    *,
    epochs: int,
    batch_size: int,
    checkpoint_path: Path,
    report_path: Path,
    workers: int = 1,
) -> dict[str, Any]:
    if epochs < 1:
        raise ValueError("Training requires at least one epoch.")
    if batch_size < 1 or workers < 0:
        raise ValueError("Batch size must be positive and worker count cannot be negative.")
    if checkpoint_path.exists():
        raise FileExistsError(f"Refusing to overwrite modality checkpoint: {checkpoint_path}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite modality evaluation report: {report_path}")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = build_split_samples()
    train_loader = DataLoader(
        ModalityImageDataset(samples["train"], training_transform()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        persistent_workers=False,
        pin_memory=device.type == "cuda",
    )
    evaluation_transform = modality_transform()
    val_loader = DataLoader(
        ModalityImageDataset(samples["val"], evaluation_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        persistent_workers=False,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        ModalityImageDataset(samples["test"], evaluation_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        persistent_workers=False,
        pin_memory=device.type == "cuda",
    )
    external_loader = DataLoader(
        ModalityImageDataset(build_seaclear2_external_samples(), evaluation_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = build_modality_model(pretrained=True).to(device)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("layer4.") or name.startswith("fc.")
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 2e-5},
            {"params": model.fc.parameters(), "lr": 2e-4},
        ],
        weight_decay=1e-4,
    )
    criterion = torch.nn.CrossEntropyLoss()
    epoch_metrics = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * labels.size(0)
            seen += labels.size(0)
        validation_logits, validation_labels = infer_logits(model, val_loader, device)
        epoch_metrics.append(
            {
                "epoch": epoch + 1,
                "training_loss": total_loss / max(1, seen),
                "validation_accuracy": float(
                    (validation_logits.argmax(dim=1) == validation_labels).float().mean()
                ),
            }
        )
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Training loss: {epoch_metrics[-1]['training_loss']:.5f} | "
            f"Validation accuracy: {epoch_metrics[-1]['validation_accuracy']:.4f}",
            flush=True,
        )

    validation_logits, validation_labels = infer_logits(model, val_loader, device)
    temperature = calibrate_temperature(validation_logits, validation_labels)
    calibrated_validation_logits = validation_logits / temperature
    confidence_threshold, validation_report = select_confidence_threshold(
        calibrated_validation_logits,
        validation_labels,
    )
    test_logits, test_labels = infer_logits(model, test_loader, device)
    test_report = evaluate_logits(
        test_logits / temperature,
        test_labels,
        confidence_threshold=confidence_threshold,
    )
    external_logits, external_labels = infer_logits(model, external_loader, device)
    external_report = evaluate_logits(
        external_logits / temperature,
        external_labels,
        confidence_threshold=confidence_threshold,
    )
    checkpoint = {
        "architecture": MODALITY_CLASSIFIER_VERSION,
        "classes": MODALITY_CLASSES,
        "model_state": model.cpu().state_dict(),
        "image_size": 224,
        "temperature": temperature,
        "confidence_threshold": confidence_threshold,
        "training_dataset": {
            "sonar": "DRISHTI official train split",
            "camera": "SeaClear Marine Debris train locations (Bistrina, Slano)",
        },
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)
    report = {
        "architecture": MODALITY_CLASSIFIER_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path.relative_to(ROOT_DIR)),
        "device": str(device),
        "epochs": epochs,
        "training_sample_count": len(samples["train"]),
        "training_samples_by_class": {
            name: sum(label == index for _, label in samples["train"])
            for index, name in enumerate(MODALITY_CLASSES)
        },
        "validation_sample_count": len(samples["val"]),
        "test_sample_count": len(samples["test"]),
        "class_mapping": {str(index): name for index, name in enumerate(MODALITY_CLASSES)},
        "validation": validation_report,
        "test": test_report,
        "external_test": {
            "dataset": "SeaClear2.0 paired camera and side-scan sonar imagery",
            "split": "all audited image files; excluded from training and threshold calibration",
            **external_report,
        },
        "temperature": temperature,
        "confidence_threshold": confidence_threshold,
        "split_provenance": {
            "sonar": "DRISHTI train/val/test file splits; SubPipeMini2 is excluded because its timestamps overlap DRISHTI.",
            "camera": "SeaClear site-disjoint train/val/test split; test is the held-out Marseille site.",
        },
        "limitations": [
            "Unknown / Uncertain is a confidence-based abstention, not a separately trained unknown class.",
            "Validation and test only cover DRISHTI sonar and SeaClear underwater-camera imagery.",
            "Images from unrepresented sensors, processing pipelines, or domains may be misclassified; manual override remains available.",
            "Modality prediction identifies image type only and does not indicate objects or hazards.",
        ],
        "epochs_detail": epoch_metrics,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved modality classifier: {checkpoint_path}")
    print(
        f"Held-out test accuracy: {test_report['accuracy']:.4f}; "
        f"accepted coverage: {test_report['abstention']['coverage']:.4f}; "
        f"accepted accuracy: {test_report['abstention']['accepted_accuracy']}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.evaluate_only:
        evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            report_path=args.report,
            batch_size=args.batch_size,
            workers=args.workers,
        )
        return
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        checkpoint_path=args.checkpoint,
        report_path=args.report,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
