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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=list(ROLES), default="dev")
    parser.add_argument("--scale", type=float, default=1.0, help="enlarge each crop first")
    parser.add_argument("--final", action="store_true", help="required to score the test set")
    parser.add_argument(
        "--output",
        type=Path,
        help="default: runs/reading/rapidocr_<split>_x<scale>.json",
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
        read = read_crop(engine, upscale(crop(photo, done[code]["box"]), args.scale))
        counts = error_counts(done[code]["text"], read)
        items.append({"code": code, "read": read, "truth": done[code]["text"], **counts})

    output = args.output or Path(f"runs/reading/rapidocr_{args.split}_x{args.scale:g}.json")
    scores = rates(items)
    empty = sum(not item["read"] for item in items)
    scores.update(reader="rapidocr", split=args.split, scale=args.scale)
    scores.update(photos=len(items), empty=empty)
    print(json.dumps(scores, indent=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"scores": scores, "items": items}, indent=1))
    print(f"written to {output}")


if __name__ == "__main__":
    main()
