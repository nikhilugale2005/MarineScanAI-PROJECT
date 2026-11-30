import argparse
from pathlib import Path

from PIL import Image, ImageDraw

if __package__:
    from .common import TRAIN_IMAGE_DIR, TRAIN_LABEL_DIR
else:
    from common import TRAIN_IMAGE_DIR, TRAIN_LABEL_DIR

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def annotate_image(image_path: Path, label_path: Path, output_path: Path) -> Path:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Expected five YOLO fields at {label_path}:{line_number}")
        class_id, center_x, center_y, box_width, box_height = map(float, fields)
        x1 = (center_x - box_width / 2) * width
        y1 = (center_y - box_height / 2) * height
        x2 = (center_x + box_width / 2) * width
        y2 = (center_y + box_height / 2) * height
        draw.rectangle((x1, y1, x2, y2), outline="lime", width=2)
        draw.text((x1, max(0, y1 - 12)), f"class {int(class_id)}", fill="lime")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing image: {output_path}")
    image.save(output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw YOLO annotations and save visualized images.")
    parser.add_argument("--images-dir", type=Path, default=TRAIN_IMAGE_DIR)
    parser.add_argument("--labels-dir", type=Path, default=TRAIN_LABEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("results/annotation_visualizations"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        path for path in args.images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if args.limit is not None:
        image_paths = image_paths[:args.limit]
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in {args.images_dir}")
    for image_path in image_paths:
        label_path = args.labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            print(f"Skipping image without labels: {image_path}")
            continue
        output_path = args.output_dir / f"{image_path.stem}_annotated{image_path.suffix}"
        print(annotate_image(image_path, label_path, output_path))


if __name__ == "__main__":
    main()
