"""Reference score: RapidOCR (PaddleOCR models) reading the hand-drawn boxes of the test photos.

    uv run --extra ocr python -m inci_lens.reading.baseline --final

The boxes are the true ones, so the score measures reading only, not the detector. The 80 test
photos are scored once per finished reader: it needs --final.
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

OUTPUT_PATH = Path("runs/reading/rapidocr_test.json")


def crop(photo: np.ndarray, box: dict) -> np.ndarray:
    """Cut a box given as fractions of the photo."""
    height, width = photo.shape[:2]
    top, bottom = int(box["ymin"] * height), int(np.ceil(box["ymax"] * height))
    left, right = int(box["xmin"] * width), int(np.ceil(box["xmax"] * width))
    return photo[top:bottom, left:right]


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


def test_codes(frozen: Path = FROZEN_PATH) -> list[str]:
    with frozen.open(newline="", encoding="utf-8") as file:
        return [row["code"] for row in csv.DictReader(file) if row["role"] == "test"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--final", action="store_true", help="required to score the test set")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    if not args.final:
        raise SystemExit("The test set is scored once per finished reader: add --final.")

    from rapidocr import RapidOCR

    engine = RapidOCR()
    done = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    items = []
    for code in test_codes():
        photo = cv2.imread(str(ANNOTATION_DIR / "photos" / f"{code}.jpg"))
        read = read_crop(engine, crop(photo, done[code]["box"]))
        counts = error_counts(done[code]["text"], read)
        items.append({"code": code, "read": read, "truth": done[code]["text"], **counts})

    scores = rates(items)
    scores.update(reader="rapidocr", photos=len(items), empty=sum(not i["read"] for i in items))
    print(json.dumps(scores, indent=1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scores": scores, "items": items}, indent=1))
    print(f"written to {args.output}")


if __name__ == "__main__":
    main()
