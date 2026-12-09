"""Read-only readiness checks for a MarineScanAI workstation or deployment."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ANOMALY_THRESHOLD_PATH,
    AUTOENCODER_CHECKPOINT_PATH,
    AUTOENCODER_EVALUATION_PATH,
    MODALITY_CLASSIFIER_CHECKPOINT_PATH,
    RESULTS_ROOT,
    YOLO_CHECKPOINT_PATH,
    YOLO_EVALUATION_PATH,
)
from src.database import DB_PATH  # noqa: E402


@dataclass(frozen=True)
class Check:
    status: str
    name: str
    detail: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def writable_directory(path: Path) -> bool:
    path.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=".marinescanai-check-", dir=path, delete=True):
        pass
    return True


def run_checks() -> list[Check]:
    checks: list[Check] = []
    required_files = (
        ("Sonar YOLO checkpoint", YOLO_CHECKPOINT_PATH),
        ("Sonar autoencoder checkpoint", AUTOENCODER_CHECKPOINT_PATH),
        ("Autoencoder review threshold", ANOMALY_THRESHOLD_PATH),
        ("YOLO evaluation report", YOLO_EVALUATION_PATH),
        ("Autoencoder evaluation report", AUTOENCODER_EVALUATION_PATH),
    )
    for label, path in required_files:
        checks.append(
            Check(
                "PASS" if path.is_file() and path.stat().st_size > 0 else "BLOCK",
                label,
                str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            )
        )

    if YOLO_CHECKPOINT_PATH.is_file() and YOLO_EVALUATION_PATH.is_file():
        try:
            evaluation = json.loads(YOLO_EVALUATION_PATH.read_text(encoding="utf-8"))
            expected_hash = str(evaluation.get("checkpoint_sha256", "")).casefold()
            actual_hash = sha256_file(YOLO_CHECKPOINT_PATH)
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            checks.append(Check("BLOCK", "YOLO evaluation provenance", f"Could not verify: {exc}"))
        else:
            matches = bool(expected_hash) and expected_hash == actual_hash
            checks.append(
                Check(
                    "PASS" if matches else "BLOCK",
                    "YOLO evaluation provenance",
                    "Evaluation report matches the configured checkpoint."
                    if matches
                    else f"Report SHA-256 {expected_hash or 'missing'} does not match configured model {actual_hash}.",
                )
            )

    if AUTOENCODER_CHECKPOINT_PATH.is_file():
        expected_autoencoder_hash = sha256_file(AUTOENCODER_CHECKPOINT_PATH)
        try:
            threshold_payload = json.loads(ANOMALY_THRESHOLD_PATH.read_text(encoding="utf-8"))
            evaluation_payload = json.loads(AUTOENCODER_EVALUATION_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            checks.append(Check("BLOCK", "Autoencoder provenance", f"Could not verify: {exc}"))
        else:
            threshold_hash = str(threshold_payload.get("checkpoint_sha256", "")).casefold()
            evaluation_hash = str(evaluation_payload.get("checkpoint_sha256", "")).casefold()
            matches = threshold_hash == expected_autoencoder_hash == evaluation_hash
            checks.append(
                Check(
                    "PASS" if matches else "BLOCK",
                    "Autoencoder provenance",
                    "Threshold and evaluation match the configured checkpoint."
                    if matches
                    else "The threshold, evaluation, and configured checkpoint hashes must all match.",
                )
            )

    try:
        writable_directory(RESULTS_ROOT / "inspection_history")
        checks.append(Check("PASS", "Inspection evidence storage", "Writable"))
    except OSError as exc:
        checks.append(Check("BLOCK", "Inspection evidence storage", str(exc)))

    try:
        writable_directory(DB_PATH.parent)
        checks.append(Check("PASS", "Database directory", "Writable"))
    except OSError as exc:
        checks.append(Check("BLOCK", "Database directory", str(exc)))

    free_bytes = shutil.disk_usage(RESULTS_ROOT if RESULTS_ROOT.exists() else ROOT).free
    checks.append(
        Check(
            "PASS" if free_bytes >= 2 * 1024**3 else "WARN",
            "Free disk space",
            f"{free_bytes / (1024**3):.1f} GiB available; 2 GiB is the advisory minimum.",
        )
    )

    auth_required = os.environ.get("MARINESCANAI_AUTH_REQUIRED", "false").strip().casefold() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if auth_required:
        allowed = {
            email.strip().casefold()
            for email in os.environ.get("MARINESCANAI_ALLOWED_EMAILS", "").split(",")
            if email.strip()
        }
        secret_path = ROOT / ".streamlit" / "secrets.toml"
        try:
            secrets_data = tomllib.loads(secret_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            secrets_data = {}
        auth_config = secrets_data.get("auth") or {}
        auth_fields = {"redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url"}
        configured = auth_fields.issubset(auth_config)
        has_authlib = importlib.util.find_spec("authlib") is not None
        ready = bool(allowed) and configured and has_authlib
        details = []
        if not allowed:
            details.append("email allowlist is empty")
        if not configured:
            details.append("OIDC settings are incomplete")
        if not has_authlib:
            details.append("Authlib is not installed")
        checks.append(
            Check(
                "PASS" if ready else "BLOCK",
                "Required organization sign-in",
                "OIDC configuration and reviewer allowlist are present."
                if ready
                else "; ".join(details),
            )
        )
    else:
        checks.append(
            Check(
                "WARN",
                "Access control",
                "Local mode has no sign-in. Keep this app on a trusted workstation or enable OIDC before network access.",
            )
        )

    if not MODALITY_CLASSIFIER_CHECKPOINT_PATH.is_file():
        checks.append(
            Check(
                "WARN",
                "Automatic modality classification",
                "Classifier checkpoint is absent; images require manual modality confirmation.",
            )
        )
    else:
        checks.append(Check("PASS", "Automatic modality classification", "Checkpoint is present."))

    return checks


def main() -> int:
    checks = run_checks()
    for check in checks:
        print(f"{check.status:5}  {check.name}: {check.detail}")
    blockers = sum(check.status == "BLOCK" for check in checks)
    warnings = sum(check.status == "WARN" for check in checks)
    print(f"\n{len(checks)} checks · {blockers} blocker(s) · {warnings} warning(s)")
    return 1 if blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())
