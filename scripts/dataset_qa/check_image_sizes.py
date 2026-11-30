import argparse
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

if __package__:
    from .common import add_dataset_root_argument
else:
    from common import add_dataset_root_argument


def main() -> None:
    parser = argparse.ArgumentParser(description="Count image dimensions by dataset split.")
    add_dataset_root_argument(parser)
    args = parser.parse_args()

    for split in ("train", "val", "test"):
        image_dir = args.dataset_root / split / "images"
        sizes: Counter[tuple[int, int]] = Counter()
        for image_path in sorted(image_dir.iterdir()) if image_dir.is_dir() else ():
            if not image_path.is_file():
                continue
            try:
                with Image.open(image_path) as image:
                    sizes[image.size] += 1
            except (OSError, UnidentifiedImageError) as exc:
                print(f"Could not read {image_path}: {exc}")
        print(f"\n{split.upper()}")
        for size, count in sorted(sizes.items()):
            print(f"{size}: {count}")


if __name__ == "__main__":
    main()
