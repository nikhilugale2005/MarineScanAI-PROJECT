from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AI4SHIPWRECKS_ROOT
from src.segmentation import validate_ai4shipwrecks_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate AI4Shipwrecks image/mask pairs without modifying the dataset."
    )
    parser.add_argument("--dataset-root", type=Path, default=AI4SHIPWRECKS_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        raise FileExistsError(f"Refusing to overwrite validation report: {args.output}")

    report = validate_ai4shipwrecks_dataset(args.dataset_root)
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is None:
        print(serialized)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite validation report: {args.output}")
    args.output.write_text(serialized + "\n", encoding="utf-8")
    print(f"Saved validation report: {args.output}")


if __name__ == "__main__":
    main()
