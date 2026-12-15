"""Label real photos with text-line boxes, using the RapidOCR detector as the annotator.

The YOLO line detector trained on synthetic paragraphs does not transfer to real labels (angle,
curvature, fonts). Real photos have no line boxes, so the boxes of the permissive RapidOCR
detector are kept as pseudo-labels, after filtering the crops where it is unreliable, and mixed
with the synthetic paragraphs. Only the training photos of the detection set are used (the
products of the frozen evaluation sets are never in it): the dev and test photos stay unseen.

    uv run --extra ocr python -m inci_lens.detection.pseudo_lines --zip data/lines_real.zip
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from inci_lens.detection.dataset import YOLO_DIR
from inci_lens.synthetic.paragraphs import CLASS_NAME, pack

OUTPUT_DIR = Path("data/lines_real")
MIN_LINES = 4  # a crop where the detector finds fewer lines is a bad lesson
MAX_OVERLAP = 0.3  # share of the smaller box covered by another one
MIN_HEIGHT = 8  # pixels
MAX_HEIGHT_SPREAD = 0.45  # std / median of the line heights: lines of one list look alike
MIN_MEAN_CONFIDENCE = 0.8  # of the RapidOCR reading of the lines: boxes on a texture read badly
MIN_LINE_CONFIDENCE = 0.5
MIN_ASPECT = 3.0  # median width / height: a text line is long and flat
MAX_SIDE = 1280
MARGIN = 0.02  # contributor boxes are tight: keep a little context


def crop_box(image: np.ndarray, label: str) -> np.ndarray:
    """The part of the photo inside a YOLO box line (class, centre x/y, width, height)."""
    height, width = image.shape[:2]
    _, cx, cy, w, h = (float(v) for v in label.split()[:5])
    left, right = max(cx - w / 2 - MARGIN, 0.0), min(cx + w / 2 + MARGIN, 1.0)
    top, bottom = max(cy - h / 2 - MARGIN, 0.0), min(cy + h / 2 + MARGIN, 1.0)
    return image[
        round(top * height) : round(bottom * height), round(left * width) : round(right * width)
    ]


def shrink(image: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    scale = max_side / max(image.shape[:2])
    if scale >= 1:
        return image
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def height_of(quad: np.ndarray) -> float:
    return float(np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2


def overlap(first: np.ndarray, second: np.ndarray) -> float:
    """Share of the smaller quad that the other one covers."""
    area, _ = cv2.intersectConvexConvex(first.astype(np.float32), second.astype(np.float32))
    smaller = min(
        cv2.contourArea(first.astype(np.float32)), cv2.contourArea(second.astype(np.float32))
    )
    return area / smaller if smaller > 0 else 1.0


def width_of(quad: np.ndarray) -> float:
    return float(np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2


def keep_quads(quads: np.ndarray) -> np.ndarray | None:
    """Drop the tiny boxes, then say the crop is unusable (None) if too few lines remain, if the
    boxes do not look like the lines of one list, or if they cover each other (the detector
    merged or split lines: the labels are unreliable)."""
    kept = [q for q in quads if height_of(q) >= MIN_HEIGHT]
    if len(kept) < MIN_LINES:
        return None
    heights = np.array([height_of(q) for q in kept])
    widths = np.array([width_of(q) for q in kept])
    if heights.std() / np.median(heights) > MAX_HEIGHT_SPREAD:
        return None
    if np.median(widths / heights) < MIN_ASPECT:
        return None
    for i, first in enumerate(kept):
        if any(overlap(first, second) > MAX_OVERLAP for second in kept[i + 1 :]):
            return None
    return np.stack(kept)


def label_text(quads: np.ndarray, shape: tuple[int, int]) -> str:
    height, width = shape
    rows = []
    for quad in quads:
        fractions = np.clip(quad / np.array([width, height]), 0.0, 1.0).ravel()
        rows.append("0 " + " ".join(f"{value:.6f}" for value in fractions))
    return "\n".join(rows) + "\n"


def pseudo_label(engine, image: np.ndarray) -> str | None:
    """The OBB label text of one crop, or None when the detector is not reliable on it.

    The lines are also read: a real text line is read with a high confidence, a texture or a
    barcode that looks like lines is not.
    """
    result = engine(image, use_det=True, use_cls=False, use_rec=True)
    if result.boxes is None or len(result.boxes) == 0 or result.scores is None:
        return None
    quads, scores = np.asarray(result.boxes), np.asarray(result.scores, float)
    kept = keep_quads(quads)
    if kept is None or len(kept) != len(quads):
        return None
    if scores.mean() < MIN_MEAN_CONFIDENCE or scores.min() < MIN_LINE_CONFIDENCE:
        return None
    return label_text(kept, image.shape[:2])


def build(source: Path, output: Path, limit: int | None = None) -> dict[str, int]:
    from rapidocr import RapidOCR

    from inci_lens.data.splits import frozen_codes
    from inci_lens.reading.pipeline import PERMISSIVE

    engine = RapidOCR(params=PERMISSIVE)
    frozen = frozen_codes()
    counts = {"train": 0, "val": 0, "skipped": 0}
    for split in ("train", "val"):
        photos = sorted((source / "images" / split).glob("*"))[:limit]
        for photo in photos:
            if photo.stem.split("_")[0] in frozen:
                raise ValueError(f"{photo.name} belongs to a frozen evaluation set.")
            image = cv2.imread(str(photo.resolve()))
            boxes = (source / "labels" / split / f"{photo.stem}.txt").read_text().splitlines()
            for number, box in enumerate(boxes):
                part = shrink(crop_box(image, box))
                label = pseudo_label(engine, part) if min(part.shape[:2]) > 0 else None
                if label is None:
                    counts["skipped"] += 1
                    continue
                name = f"real_{photo.stem}_{number}"
                for kind in ("images", "labels"):
                    (output / kind / split).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(
                    str(output / "images" / split / f"{name}.jpg"),
                    part,
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
                (output / "labels" / split / f"{name}.txt").write_text(label, encoding="utf-8")
                counts[split] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, default=YOLO_DIR, help="the detection photo set")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--limit", type=int, help="only the first photos of each split")
    parser.add_argument("--zip", type=Path, help="also pack the result into this archive")
    args = parser.parse_args()
    counts = build(args.source, args.output, args.limit)
    print(
        f"{counts['train']} train and {counts['val']} val crops ({counts['skipped']} skipped)"
        f" of class {CLASS_NAME!r} in {args.output}"
    )
    if args.zip:
        print(f"{pack(args.output, args.zip)} files in {args.zip}")


if __name__ == "__main__":
    main()
