import argparse
from pathlib import Path

if __package__:
    from .common import add_dataset_root_argument
else:
    from common import add_dataset_root_argument


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize images, labels, and annotation rows for one split.")
    add_dataset_root_argument(parser)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    args = parser.parse_args()

    split_dir = args.dataset_root / args.split
    image_dir = split_dir / "images"
    label_dir = split_dir / "labels"
    image_count = sum(path.is_file() for path in image_dir.iterdir()) if image_dir.is_dir() else 0
    labels = list(label_dir.glob("*.txt")) if label_dir.is_dir() else []
    annotation_count = 0
    malformed_count = 0
    for label_path in labels:
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            annotation_count += 1
            malformed_count += len(line.split()) != 5

    print(f"Split: {args.split}")
    print(f"Images: {image_count}")
    print(f"Label files: {len(labels)}")
    print(f"Annotations: {annotation_count}")
    print(f"Malformed annotation rows: {malformed_count}")


if __name__ == "__main__":
    main()
