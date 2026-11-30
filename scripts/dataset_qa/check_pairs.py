import argparse
from pathlib import Path

if __package__:
    from .common import add_dataset_root_argument
else:
    from common import add_dataset_root_argument

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check dataset image/label pairs and extensions.")
    add_dataset_root_argument(parser)
    args = parser.parse_args()

    for split in ("train", "val", "test"):
        image_dir = args.dataset_root / split / "images"
        label_dir = args.dataset_root / split / "labels"
        images = [
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ] if image_dir.is_dir() else []
        labels = list(label_dir.glob("*.txt")) if label_dir.is_dir() else []
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        print(f"\n{split.upper()}")
        print(f"Images: {len(images)}")
        print(f"Labels: {len(labels)}")
        print(f"Missing labels: {len(image_stems - label_stems)}")
        print(f"Missing images: {len(label_stems - image_stems)}")


if __name__ == "__main__":
    main()
