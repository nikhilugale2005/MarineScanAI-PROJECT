import argparse
import math
from pathlib import Path

if __package__:
    from .common import add_dataset_root_argument
else:
    from common import add_dataset_root_argument


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate normalized YOLO detection labels.")
    add_dataset_root_argument(parser)
    parser.add_argument("--num-classes", type=int, default=5)
    args = parser.parse_args()
    if args.num_classes <= 0:
        parser.error("--num-classes must be positive.")

    for split in ("train", "val", "test"):
        label_dir = args.dataset_root / split / "labels"
        total = invalid = 0
        for label_path in sorted(label_dir.glob("*.txt")) if label_dir.is_dir() else ():
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                total += 1
                fields = line.split()
                try:
                    if len(fields) != 5:
                        raise ValueError("expected five fields")
                    class_value, *box = map(float, fields)
                    class_id = int(class_value)
                    if class_value != class_id or not 0 <= class_id < args.num_classes:
                        raise ValueError("class id out of range")
                    if not all(math.isfinite(value) for value in box):
                        raise ValueError("coordinates must be finite")
                    x, y, width, height = box
                    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                        raise ValueError("normalized coordinates out of range")
                except ValueError as exc:
                    invalid += 1
                    print(f"{label_path}:{line_number}: {exc}")
        print(f"{split.upper()}: annotations={total}, invalid={invalid}")


if __name__ == "__main__":
    main()
