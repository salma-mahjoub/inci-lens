"""Build the YOLO training set from the contributor boxes.

One class: "ingredients". The split is made by product, never by photo: a product with several
photos or boxes lands entirely in train or entirely in val, so that val measures generalisation
to new products. Products of the frozen evaluation sets never appear here.
"""

import argparse
import hashlib
import shutil
from collections import defaultdict
from pathlib import Path

import cv2

from inci_lens.data.boxes import BOXES_PATH, PHOTO_DIR, Annotation, read_annotations
from inci_lens.data.splits import frozen_codes

YOLO_DIR = Path("data/yolo")
SALT = "inci-lens-detection-v1"
VAL_SHARE = 0.15
CLASS_NAMES = ["ingredients"]


def split_of(code: str, val_share: float = VAL_SHARE) -> str:
    """Return "train" or "val" from the barcode alone, so the split is reproducible."""
    digest = hashlib.sha256(f"{SALT}:{code}".encode()).digest()
    return "val" if int.from_bytes(digest[:8], "big") / 2**64 < val_share else "train"


def yolo_line(annotation: Annotation) -> str:
    """Class, then centre and size of the box as fractions of the photo."""
    width = annotation.xmax - annotation.xmin
    height = annotation.ymax - annotation.ymin
    x = annotation.xmin + width / 2
    y = annotation.ymin + height / 2
    return f"0 {x:.6f} {y:.6f} {width:.6f} {height:.6f}"


def group_by_photo(annotations: list[Annotation]) -> dict[str, list[Annotation]]:
    photos: dict[str, list[Annotation]] = defaultdict(list)
    for annotation in annotations:
        photos[annotation.file].append(annotation)
    return photos


def build(
    annotations: list[Annotation],
    photo_dir: Path = PHOTO_DIR,
    output: Path = YOLO_DIR,
    excluded: frozenset[str] = frozenset(),
) -> dict[str, int]:
    """Write images (links), labels and dataset.yaml. Return the counts by split."""
    leaked = {a.code for a in annotations} & excluded
    if leaked:
        raise ValueError(f"{len(leaked)} products of the evaluation sets are in the boxes.")
    if output.exists():
        shutil.rmtree(output)

    counts = {"train": 0, "val": 0, "train_boxes": 0, "val_boxes": 0, "missing": 0}
    for file, boxes in sorted(group_by_photo(annotations).items()):
        source = (photo_dir / file).resolve()
        if not source.exists() or cv2.imread(str(source)) is None:
            counts["missing"] += 1
            continue
        split = split_of(boxes[0].code)
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)
        (output / "images" / split / file).symlink_to(source)
        label = (output / "labels" / split / file).with_suffix(".txt")
        label.write_text("\n".join(yolo_line(box) for box in boxes) + "\n", encoding="utf-8")
        counts[split] += 1
        counts[f"{split}_boxes"] += len(boxes)

    output.mkdir(parents=True, exist_ok=True)
    names = "\n".join(f"  {number}: {name}" for number, name in enumerate(CLASS_NAMES))
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n",
        encoding="utf-8",
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", type=Path, default=BOXES_PATH)
    args = parser.parse_args()

    annotations = read_annotations(args.boxes)
    counts = build(annotations, excluded=frozenset(frozen_codes()))
    print(f"train: {counts['train']} photos, {counts['train_boxes']} boxes")
    print(f"val:   {counts['val']} photos, {counts['val_boxes']} boxes")
    print(f"skipped (photo missing or unreadable): {counts['missing']}")
    print(f"dataset file: {YOLO_DIR / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
