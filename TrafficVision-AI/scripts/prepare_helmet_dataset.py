"""Extract a Roboflow YOLOv8 zip and map labels to the joint helmet model."""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import zipfile


CLASS_MAP = {0: 0, 1: 2, 2: 1}  # bike, helmet, no-helmet -> joint model order
SPLITS = ("train", "valid", "test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Roboflow YOLOv8 dataset zip")
    parser.add_argument("--output", type=Path, default=Path("datasets/helmet-joint"))
    args = parser.parse_args()
    if not args.archive.is_file():
        raise SystemExit(f"Archive not found: {args.archive}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        for entry in archive.infolist():
            target = (output / Path(*PurePosixPath(entry.filename).parts)).resolve()
            if output not in target.parents and target != output:
                raise SystemExit(f"Unsafe path in zip: {entry.filename}")
        archive.extractall(output)

    for split in SPLITS:
        labels = output / split / "labels"
        if not labels.is_dir():
            raise SystemExit(f"Missing labels directory: {labels}")
        for label_path in labels.glob("*.txt"):
            rewritten = []
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                fields = line.split()
                if not fields:
                    continue
                try:
                    class_id = int(fields[0])
                except ValueError as error:
                    raise SystemExit(f"Invalid class at {label_path}:{line_number}") from error
                if class_id == 3:  # Number plates are outside the helmet model's scope.
                    continue
                if class_id not in CLASS_MAP:
                    raise SystemExit(f"Unexpected annotation at {label_path}:{line_number}: {line}")
                try:
                    coordinates = [float(value) for value in fields[1:]]
                except ValueError as error:
                    raise SystemExit(f"Invalid coordinates at {label_path}:{line_number}") from error
                if len(coordinates) == 4:  # YOLO center-x, center-y, width, height.
                    box = coordinates
                elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:  # YOLO polygon.
                    xs, ys = coordinates[::2], coordinates[1::2]
                    left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
                    box = [(left + right) / 2, (top + bottom) / 2, right - left, bottom - top]
                else:
                    raise SystemExit(f"Expected a YOLO box or polygon at {label_path}:{line_number}")
                rewritten.append(str(CLASS_MAP[class_id]) + " " + " ".join(f"{value:.8g}" for value in box))
            label_path.write_text("\n".join(rewritten) + ("\n" if rewritten else ""), encoding="utf-8")

    yaml = f"""path: {output.as_posix()}
train: train/images
val: valid/images
test: test/images
nc: 3
names: [BikeWithRider, NoHelmet, Helmet]
"""
    (output / "data.yaml").write_text(yaml, encoding="utf-8")
    images = sorted(
        path
        for split in SPLITS
        for path in (output / split / "images").iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    image_list = output / "all_images.txt"
    image_list.write_text("\n".join(path.as_posix() for path in images) + "\n", encoding="utf-8")
    all_yaml = f"""path: {output.as_posix()}
train: all_images.txt
val: all_images.txt
nc: 3
names: [BikeWithRider, NoHelmet, Helmet]
"""
    (output / "all-data.yaml").write_text(all_yaml, encoding="utf-8")
    print(f"Prepared joint class labels and dataset config: {output / 'data.yaml'}")
    print(f"Prepared all {len(images)} Roboflow images for full-pool training: {output / 'all-data.yaml'}")


if __name__ == "__main__":
    main()
