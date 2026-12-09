"""CLI entrypoint to generate Phase 1 derived validation and split manifests."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manifests import write_phase1_manifests


def main() -> None:
    parser = argparse.ArgumentParser(description="Build read-only Phase 1 dataset manifests.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination folder for derived manifests (defaults to dataset_audit_reports/manifests).",
    )
    args = parser.parse_args()
    outputs = write_phase1_manifests(args.output_dir)
    print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
