"""Generate a read-only model-artifact provenance summary."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ANOMALY_THRESHOLD_PATH,
    AUTOENCODER_CHECKPOINT_PATH,
    SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH,
    YOLO_CHECKPOINT_PATH,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Write model checkpoint hashes and report paths.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "model_checkpoint_manifest.json",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite manifest: {args.output}")

    artifacts = (
        ("sonar_yolo", YOLO_CHECKPOINT_PATH),
        ("sonar_autoencoder", AUTOENCODER_CHECKPOINT_PATH),
        ("shipwreck_unet", SHIPWRECK_SEGMENTATION_CHECKPOINT_PATH),
        (
            "shipwreck_unet_v2",
            PROJECT_ROOT / "models" / "shipwreck_unet_v2_20261208.pth",
        ),
        ("anomaly_threshold", ANOMALY_THRESHOLD_PATH),
        ("camera_yolo", PROJECT_ROOT / "models" / "seaclear_camera_yolo.pt"),
        ("camera_deeplabv3", PROJECT_ROOT / "models" / "camera_deeplabv3.pth"),
        ("camera_resnet18", PROJECT_ROOT / "models" / "camera_resnet18.pth"),
        (
            "camera_resnet18_v2_candidate",
            PROJECT_ROOT / "models" / "camera_resnet18_v2_20261208.pth",
        ),
        ("camera_efficientnet_b0", PROJECT_ROOT / "models" / "camera_efficientnet_b0.pth"),
    )
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": {
            name: {
                "path": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path),
                "exists": path.is_file(),
                "sha256": sha256_file(path) if path.is_file() else None,
            }
            for name, path in artifacts
        },
        "saved_evaluations": {
            "sonar_yolo": "results/evaluations/runtime_release_20261208_candidate/yolo_evaluation.json",
            "sonar_autoencoder": "results/evaluations/runtime_release_20261208_candidate/autoencoder_evaluation.json",
            "shipwreck_unet": "results/evaluations/shipwreck_unet_test.json",
            "shipwreck_unet_v2": "results/evaluations/shipwreck_unet_v2_20261208_test.json",
            "camera_yolo": "results/evaluations/camera_yolo_eval.json",
            "camera_deeplabv3": "results/evaluations/camera_deeplabv3_eval.json",
            "camera_resnet18": "results/evaluations/camera_resnet18_eval.json",
            "camera_resnet18_v2_candidate": "results/evaluations/camera_resnet18_v2_20261208.json",
            "camera_efficientnet_b0": "results/evaluations/camera_efficientnet_b0_eval.json",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
