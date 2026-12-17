"""Cut real text lines from training photos, to be transcribed by hand and fine-tune the reader.

    uv run --extra ocr --extra trocr python -m inci_lens.annotation.lines_prepare \
        --model models/trocr-hard/best

Lines come from the ingredient boxes of the detection training set only (the products of the dev
and test sets are never in it). Each crop is turned upright, its lines are found with RapidOCR and
straightened, and the current reader proposes a text that the annotator corrects. A few lines per
photo, so that many different labels are seen.
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from inci_lens.data.splits import frozen_codes
from inci_lens.detection.dataset import YOLO_DIR
from inci_lens.detection.pseudo_lines import crop_box

LINES_DIR = Path("data/annotation_lines")
ITEMS_PATH = LINES_DIR / "items.json"
PER_PHOTO = 6
MIN_HEIGHT = 14  # pixels: smaller letters cannot be transcribed by eye
MIN_ASPECT = 3.0  # width / height
# Only to drop what is clearly not text: hard lines must stay, the reader has to learn them.
MIN_CONFIDENCE = 0.3


def usable(line: np.ndarray, confidence: float) -> bool:
    height, width = line.shape[:2]
    return height >= MIN_HEIGHT and width >= MIN_ASPECT * height and confidence >= MIN_CONFIDENCE


def pick(lines: list[np.ndarray], count: int, rng: random.Random) -> list[np.ndarray]:
    """A random few of the lines of one crop, kept in their top to bottom order."""
    chosen = sorted(rng.sample(range(len(lines)), min(count, len(lines))))
    return [lines[i] for i in chosen]


def candidates(source: Path, seed: int):
    """Training photos in a random but repeatable order, with their ingredient boxes."""
    frozen = frozen_codes()
    photos = sorted(p for split in ("train", "val") for p in (source / "images" / split).glob("*"))
    random.Random(seed).shuffle(photos)
    for photo in photos:
        code = photo.stem.split("_")[0]
        if code in frozen:
            raise ValueError(f"{photo.name} belongs to a frozen evaluation set.")
        labels = source / "labels" / photo.parent.name / f"{photo.stem}.txt"
        yield code, photo, labels.read_text().splitlines()


def build(model: Path, count: int, seed: int, output: Path = LINES_DIR) -> list[dict]:
    from rapidocr import RapidOCR

    from inci_lens.reading.orient import upright
    from inci_lens.reading.pipeline import PERMISSIVE, load_model, straighten

    finder, orienter = RapidOCR(params=PERMISSIVE), RapidOCR()
    reader = load_model(model)
    (output / "crops").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    items: list[dict] = []
    for code, photo, boxes in candidates(YOLO_DIR, seed):
        if len(items) >= count:
            break
        image = cv2.imread(str(photo.resolve()))
        part = crop_box(image, boxes[0]) if image is not None and boxes else None
        if part is None or min(part.shape[:2]) < MIN_HEIGHT:
            continue
        part, _ = upright(orienter, part)
        result = finder(part, use_det=True, use_cls=False, use_rec=True)
        if result.boxes is None or result.scores is None:
            continue
        lines = [
            line
            for quad, score in zip(result.boxes, result.scores, strict=True)
            if usable(line := straighten(part, np.asarray(quad)), score)
        ]
        lines = pick(lines, PER_PHOTO, rng)
        if not lines:
            continue
        for number, (line, text) in enumerate(zip(lines, reader.read(lines), strict=True)):
            name = f"{photo.stem}-{number}"
            cv2.imwrite(str(output / "crops" / f"{name}.png"), line)
            items.append({"code": name, "product": code, "text": text})
        print(f"\r{len(items)} lines", end="", flush=True)
    print()
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="TrOCR folder (proposes texts)")
    parser.add_argument(
        "--count", type=int, default=700, help="lines to prepare (some are skipped)"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if ITEMS_PATH.exists():
        raise SystemExit(f"{ITEMS_PATH} exists: delete it to prepare other lines.")
    items = build(args.model, args.count, args.seed)
    ITEMS_PATH.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} lines in {LINES_DIR}")


if __name__ == "__main__":
    main()
