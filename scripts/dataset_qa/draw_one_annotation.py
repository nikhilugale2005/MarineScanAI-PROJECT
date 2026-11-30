import argparse
from pathlib import Path

from PIL import Image, ImageDraw

if __package__:
    from .common import TRAIN_LABEL_DIR
else:
    from common import TRAIN_LABEL_DIR


def draw_annotations(image_path: Path, label_path: Path, output_path: Path) -> Path:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    image_width, image_height = image.size
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Expected five YOLO fields at {label_path}:{line_number}")
        class_id, center_x, center_y, width, height = map(float, fields)
        left = (center_x - width / 2) * image_width
        top = (center_y - height / 2) * image_height
        right = (center_x + width / 2) * image_width
        bottom = (center_y + height / 2) * image_height
        draw.rectangle((left, top, right, bottom), outline="lime", width=2)
        draw.text((left, max(0, top - 12)), f"class {int(class_id)}", fill="lime")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing image: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw YOLO boxes for one image.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--label", type=Path, help="Defaults to the matching file in --labels-dir.")
    parser.add_argument("--labels-dir", type=Path, default=TRAIN_LABEL_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    label_path = args.label or args.labels_dir / f"{args.image.stem}.txt"
    output_path = args.output or args.image.with_name(f"{args.image.stem}_annotated{args.image.suffix}")
    print(draw_annotations(args.image, label_path, output_path))


if __name__ == "__main__":
    main()
