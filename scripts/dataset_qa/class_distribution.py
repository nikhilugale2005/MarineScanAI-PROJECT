import argparse
from pathlib import Path

if __package__:
    from .common import add_dataset_root_argument
else:
    from common import add_dataset_root_argument


def main() -> None:
    parser = argparse.ArgumentParser(description="Count YOLO object annotations by class and split.")
    add_dataset_root_argument(parser)
    parser.add_argument("--num-classes", type=int, default=5)
    args = parser.parse_args()
    if args.num_classes <= 0:
        parser.error("--num-classes must be positive.")

    for split in ("train", "val", "test"):
        counts = [0] * args.num_classes
        label_dir = args.dataset_root / split / "labels"
        for label_path in sorted(label_dir.glob("*.txt")) if label_dir.is_dir() else ():
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                fields = line.split()
                try:
                    class_id = int(fields[0])
                except (ValueError, IndexError) as exc:
                    raise ValueError(f"Invalid class id in {label_path}:{line_number}") from exc
                if not 0 <= class_id < args.num_classes:
                    raise ValueError(f"Class id out of range in {label_path}:{line_number}: {class_id}")
                counts[class_id] += 1
        print(f"\n{split.upper()} annotations: {sum(counts)}")
        for class_id, count in enumerate(counts):
            print(f"class_{class_id}: {count}")


if __name__ == "__main__":
    main()
