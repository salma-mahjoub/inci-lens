"""Turn the crops made by Open Beauty Facts contributors into detection boxes.

To select an ingredient list, a contributor rotates the uploaded photo, then draws a rectangle
on it. The site keeps that rectangle, which gives a free box around the list on the original
photo. Products of the frozen evaluation sets are left out.
"""

import argparse
import csv
import gzip
import json
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import cv2

from inci_lens.data.images import DELAY_SECONDS, download_image, product_folder
from inci_lens.data.splits import frozen_codes

DUMP_PATH = Path("data/raw/openbeautyfacts-products.jsonl.gz")
PHOTO_DIR = Path("data/raw/detection")
BOXES_PATH = Path("data/processed/boxes.csv")
PREVIEW_PATH = Path("data/processed/boxes_preview.jpg")
PHOTO_PREFIX = "ingredients_"
# Coordinates are given on the 400 pixel version of the photo unless stated otherwise.
DEFAULT_FRAME = "400"
# Contributors' rectangles may overshoot the photo by a few pixels.
FRAME_TOLERANCE = 0.02
# A rectangle covering almost the whole photo says nothing about where the list is.
MAX_AREA, MIN_AREA = 0.9, 0.005
SAME_BOX_IOU = 0.8


@dataclass(frozen=True)
class Box:
    """A rectangle on the original photo, as fractions of its width and height."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def area(self) -> float:
        return (self.xmax - self.xmin) * (self.ymax - self.ymin)


@dataclass(frozen=True)
class Annotation:
    code: str
    imgid: str
    angle: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    url: str
    file: str


def iou(first: Box, second: Box) -> float:
    """Intersection over union of two boxes."""
    width = min(first.xmax, second.xmax) - max(first.xmin, second.xmin)
    height = min(first.ymax, second.ymax) - max(first.ymin, second.ymin)
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / (first.area + second.area - inter)


def to_original_frame(box: Box, angle: int) -> Box:
    """Map a box drawn on the photo rotated clockwise by `angle` back onto the original."""
    corners = [(box.xmin, box.ymin), (box.xmax, box.ymax)]
    # A point (a, b) of the original lands at (1 - b, a) after 90 degrees clockwise.
    inverse = {
        0: lambda u, v: (u, v),
        90: lambda u, v: (v, 1 - u),
        180: lambda u, v: (1 - u, 1 - v),
        270: lambda u, v: (1 - v, u),
    }[angle % 360]
    points = [inverse(u, v) for u, v in corners]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return Box(min(xs), min(ys), max(xs), max(ys))


def parse_box(entry: dict, raw_sizes: dict) -> tuple[Box, int] | None:
    """Return the box on the original photo and its rotation, or None if unusable."""
    try:
        x1, y1, x2, y2 = (float(entry[key]) for key in ("x1", "y1", "x2", "y2"))
        angle = int(float(entry.get("angle") or 0))
        frame = raw_sizes[entry.get("coordinates_image_size") or DEFAULT_FRAME]
        frame_w, frame_h = float(frame["w"]), float(frame["h"])
    except (KeyError, TypeError, ValueError):
        return None
    # A negative coordinate (-1) means that the photo was not cropped.
    if angle % 90 or min(x1, y1, x2, y2) < 0:
        return None
    if angle % 180:  # a quarter turn swaps width and height
        frame_w, frame_h = frame_h, frame_w
    box = Box(x1 / frame_w, y1 / frame_h, x2 / frame_w, y2 / frame_h)
    if box.xmax > 1 + FRAME_TOLERANCE or box.ymax > 1 + FRAME_TOLERANCE:
        return None
    if box.xmax <= box.xmin or box.ymax <= box.ymin:
        return None
    box = Box(box.xmin, box.ymin, min(box.xmax, 1), min(box.ymax, 1))
    if not MIN_AREA <= box.area <= MAX_AREA:
        return None
    return to_original_frame(box, angle), angle % 360


def ingredient_photos(product: dict) -> Iterator[tuple[str, dict, str, dict]]:
    """Yield (language, crop, photo id, sizes of the original photo) of each selected list.

    The export holds two layouts. In the older one, the crop sits in an "ingredients_xx" entry
    next to the photos. In the newer one, crops are under images > selected > ingredients and
    the original photos under images > uploaded. The crop is the same rectangle either way.
    """
    images = product.get("images") or {}
    for key, entry in images.items():
        if key.startswith(PHOTO_PREFIX) and isinstance(entry, dict):
            imgid = str(entry.get("imgid"))
            original = images.get(imgid)
            sizes = original.get("sizes") if isinstance(original, dict) else None
            yield key.removeprefix(PHOTO_PREFIX), entry, imgid, sizes or {}
    selected, uploaded = images.get("selected"), images.get("uploaded")
    if isinstance(selected, dict):
        uploaded = uploaded if isinstance(uploaded, dict) else {}
        for lang, entry in (selected.get("ingredients") or {}).items():
            if not isinstance(entry, dict):
                continue
            imgid = str(entry.get("imgid"))
            original = uploaded.get(imgid)
            sizes = original.get("sizes") if isinstance(original, dict) else None
            yield lang, entry.get("generation") or {}, imgid, sizes or {}


def product_annotations(product: dict) -> list[Annotation]:
    """Return one annotation per distinct box of a product."""
    code = product["code"]
    found: list[Annotation] = []
    for _, crop, imgid, sizes in ingredient_photos(product):
        parsed = parse_box(crop, sizes)
        if parsed is None:
            continue
        box, angle = parsed
        # The same crop is often selected for several languages.
        if any(
            a.imgid == imgid and iou(box, Box(a.xmin, a.ymin, a.xmax, a.ymax)) > SAME_BOX_IOU
            for a in found
        ):
            continue
        found.append(
            Annotation(
                code=code,
                imgid=imgid,
                angle=angle,
                xmin=round(box.xmin, 4),
                ymin=round(box.ymin, 4),
                xmax=round(box.xmax, 4),
                ymax=round(box.ymax, 4),
                url=f"{product_folder(code)}/{imgid}.jpg",
                file=f"{code}_{imgid}.jpg",
            )
        )
    return found


def extract(dump: Path = DUMP_PATH, excluded: frozenset[str] = frozenset()) -> list[Annotation]:
    annotations = []
    with gzip.open(dump, "rt", encoding="utf-8") as file:
        for line in file:
            product = json.loads(line)
            if product.get("code") and product["code"] not in excluded:
                annotations.extend(product_annotations(product))
    return annotations


def write_annotations(annotations: list[Annotation], path: Path = BOXES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[f.name for f in fields(Annotation)])
        writer.writeheader()
        writer.writerows(asdict(annotation) for annotation in annotations)


def read_annotations(path: Path = BOXES_PATH) -> list[Annotation]:
    with path.open(newline="", encoding="utf-8") as file:
        return [
            Annotation(
                code=row["code"],
                imgid=row["imgid"],
                angle=int(row["angle"]),
                xmin=float(row["xmin"]),
                ymin=float(row["ymin"]),
                xmax=float(row["xmax"]),
                ymax=float(row["ymax"]),
                url=row["url"],
                file=row["file"],
            )
            for row in csv.DictReader(file)
        ]


def draw_preview(annotations: list[Annotation], path: Path = PREVIEW_PATH, columns: int = 4) -> int:
    """Draw the boxes on the downloaded photos, as a contact sheet."""
    tiles = []
    for annotation in annotations:
        image = cv2.imread(str(PHOTO_DIR / annotation.file))
        if image is None:
            continue
        height, width = image.shape[:2]
        corners = (
            (round(annotation.xmin * width), round(annotation.ymin * height)),
            (
                round(annotation.xmax * width),
                round(annotation.ymax * height),
            ),
        )
        thickness = max(3, max(height, width) // 150)
        cv2.rectangle(image, *corners, (0, 0, 255), thickness)
        scale = 380 / max(height, width)
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        tile = cv2.copyMakeBorder(
            image,
            0,
            400 - image.shape[0],
            0,
            400 - image.shape[1],
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )
        cv2.putText(tile, f"angle {annotation.angle}", (5, 395), 0, 0.7, (255, 0, 0), 2)
        tiles.append(tile)
    if not tiles:
        return 0
    blank = tiles[0] * 0 + 255
    tiles += [blank] * (-len(tiles) % columns)
    rows = [cv2.hconcat(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    cv2.imwrite(str(path), cv2.vconcat(rows))
    return len(tiles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=int, metavar="N", help="download N original photos")
    parser.add_argument("--rotated-only", action="store_true", help="with --download or --preview")
    parser.add_argument("--preview", action="store_true", help="draw boxes on downloaded photos")
    args = parser.parse_args()

    if args.download is None and not args.preview:
        annotations = extract(excluded=frozenset(frozen_codes()))
        write_annotations(annotations)
        print(f"{'boxes':<28}{len(annotations):>8}")
        print(f"{'products':<28}{len({a.code for a in annotations}):>8}")
        for angle, count in sorted(Counter(a.angle for a in annotations).items()):
            print(f"{'rotated by ' + str(angle):<28}{count:>8}")
        return

    rows = read_annotations()
    rows = [r for r in rows if r.angle or not args.rotated_only]
    if args.download is not None:
        PHOTO_DIR.mkdir(parents=True, exist_ok=True)
        selected = rows[: args.download]
        failures = 0
        for number, annotation in enumerate(selected, start=1):
            try:
                if download_image(annotation.url, PHOTO_DIR / annotation.file):
                    time.sleep(DELAY_SECONDS)
            except OSError as error:
                failures += 1
                print(f"failed {annotation.url}: {error}")
            if number % 100 == 0 or number == len(selected):
                print(f"{number}/{len(selected)} photos, {failures} failed")
    else:
        shown = [a for a in rows if (PHOTO_DIR / a.file).exists()][:16]
        print(f"{draw_preview(shown)} tiles written to {PREVIEW_PATH}")


if __name__ == "__main__":
    main()
