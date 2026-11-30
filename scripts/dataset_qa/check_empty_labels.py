import argparse
from pathlib import Path

if __package__:
    from .common import add_dataset_root_argument
else:
    from common import add_dataset_root_argument


def main() -> None:
    parser = argparse.ArgumentParser(description="Count empty and non-empty YOLO label files.")
    add_dataset_root_argument(parser)
    args = parser.parse_args()

    for split in ("train", "val", "test"):
        label_dir = args.dataset_root / split / "labels"
        total = empty = 0
        for label_path in sorted(label_dir.glob("*.txt")):
            total += 1
            empty += not label_path.read_text(encoding="utf-8").strip()
        print(f"{split.upper()}: total={total}, non_empty={total - empty}, empty={empty}")


if __name__ == "__main__":
    main()
