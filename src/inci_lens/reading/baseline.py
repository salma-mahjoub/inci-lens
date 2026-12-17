"""Reference score: RapidOCR (PaddleOCR models) reading the hand-drawn boxes of the test photos.

    uv run --extra ocr python -m inci_lens.reading.baseline --split dev
    uv run --extra ocr python -m inci_lens.reading.baseline --split test --final

The boxes are the true ones, so the score measures reading only, not the detector. The "dev" split
is the 14 spare annotated photos, free to use while trying ideas. The 80 test photos are scored
once per finished reader: they need --final.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from inci_lens.annotation.freeze import FROZEN_PATH
from inci_lens.annotation.prepare import ANNOTATION_DIR
from inci_lens.annotation.store import ANNOTATIONS_PATH
from inci_lens.reading.metrics import error_counts, rates
from inci_lens.reading.orient import upright

ROLES = {"test": "test", "dev": "extra"}  # split name -> role in the frozen file


def crop(photo: np.ndarray, box: dict) -> np.ndarray:
    """Cut a box given as fractions of the photo."""
    height, width = photo.shape[:2]
    top, bottom = int(box["ymin"] * height), int(np.ceil(box["ymax"] * height))
    left, right = int(box["xmin"] * width), int(np.ceil(box["xmax"] * width))
    return photo[top:bottom, left:right]


def upscale(image: np.ndarray, factor: float) -> np.ndarray:
    """Enlarge a crop (cubic interpolation) so that small letters cover more pixels."""
    if factor == 1:
        return image
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """Turn an image by `angle` degrees (counter-clockwise) without cutting the corners."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width, new_height = int(height * sin + width * cos), int(height * cos + width * sin)
    matrix[0, 2] += new_width / 2 - width / 2
    matrix[1, 2] += new_height / 2 - height / 2
    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def skew_angle(image: np.ndarray, max_angle: float = 30.0, step: float = 0.5) -> float:
    """Angle (degrees) to turn the image by so that its text lines become horizontal.

    Text is dark ink on a lighter paper, or the reverse. We keep the ink pixels, try small
    rotations, and pick the one that makes the lines sharpest: when lines are horizontal, ink is
    concentrated on a few rows, so the ink density jumps the most from one row to the next.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    scale = 600 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blockSize=31, C=10
    )
    height, width = ink.shape
    page = np.full((height, width), 255, np.uint8)
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + step, step):
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), float(angle), 1.0)
        turned = cv2.warpAffine(ink, matrix, (width, height))
        inside = cv2.warpAffine(page, matrix, (width, height), flags=cv2.INTER_NEAREST)
        # Ink density per row, counted only where the turned page covers the row: otherwise the
        # empty corners created by the rotation would change the totals and bias the angle.
        density = turned.sum(axis=1, dtype=np.float64) / np.maximum(
            inside.sum(axis=1, dtype=np.float64), 1
        )
        score = float(np.sum(np.diff(density) ** 2))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def deskew(image: np.ndarray) -> np.ndarray:
    return rotate(image, skew_angle(image))


def reading_order(boxes: np.ndarray, texts: list[str]) -> str:
    """Join the detected lines from top to bottom (then left to right) into one text."""
    if len(texts) == 0:
        return ""
    tops = boxes[:, :, 1].min(axis=1)
    lefts = boxes[:, :, 0].min(axis=1)
    order = np.lexsort((lefts, tops))
    return " ".join(texts[i] for i in order)


def read_crop(engine, image: np.ndarray) -> str:
    result = engine(image)
    if result.txts is None:
        return ""
    return reading_order(np.asarray(result.boxes), list(result.txts))


def split_codes(split: str, frozen: Path = FROZEN_PATH) -> list[str]:
    with frozen.open(newline="", encoding="utf-8") as file:
        return [row["code"] for row in csv.DictReader(file) if row["role"] == ROLES[split]]


def prepare(photo: np.ndarray, box: dict, args: argparse.Namespace) -> np.ndarray:
    image = crop(photo, box)
    if args.deskew:
        image = deskew(image)
    return upscale(image, args.scale)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=list(ROLES), default="dev")
    parser.add_argument("--scale", type=float, default=1.0, help="enlarge each crop first")
    parser.add_argument("--deskew", action="store_true", help="straighten each crop first")
    parser.add_argument("--orient", action="store_true", help="turn tall crops upright first")
    parser.add_argument("--final", action="store_true", help="required to score the test set")
    parser.add_argument(
        "--output",
        type=Path,
        help="default: runs/reading/rapidocr_<split>_x<scale>[_deskew].json",
    )
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("The test set is scored once per finished reader: add --final.")

    from rapidocr import RapidOCR

    engine = RapidOCR()
    done = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    items = []
    for code in split_codes(args.split):
        photo = cv2.imread(str(ANNOTATION_DIR / "photos" / f"{code}.jpg"))
        part = prepare(photo, done[code]["box"], args)
        if args.orient:
            part, _ = upright(engine, part)
        read = read_crop(engine, part)
        counts = error_counts(done[code]["text"], read)
        items.append({"code": code, "read": read, "truth": done[code]["text"], **counts})

    output = args.output or Path(
        f"runs/reading/rapidocr_{args.split}_x{args.scale:g}{'_deskew' if args.deskew else ''}"
        f"{'_orient' if args.orient else ''}.json"
    )
    scores = rates(items)
    empty = sum(not item["read"] for item in items)
    scores.update(
        reader="rapidocr",
        split=args.split,
        scale=args.scale,
        deskew=args.deskew,
        orient=args.orient,
    )
    scores.update(photos=len(items), empty=empty)
    print(json.dumps(scores, indent=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"scores": scores, "items": items}, indent=1))
    print(f"written to {output}")


if __name__ == "__main__":
    main()
