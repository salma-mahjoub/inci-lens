"""Read the ingredient box of real photos with our own CRNN, and score it against the checked text.

    uv run --extra ocr python -m inci_lens.reading.pipeline --model models/crnn-simple --split dev
    uv run --extra ocr python -m inci_lens.reading.pipeline --model models/crnn-simple \
        --split test --final

Three steps, the same for every reader so that the comparison is fair:
1. cut the hand-drawn box out of the photo (same crops as the RapidOCR baseline);
2. find the text lines with the RapidOCR detector (detection only), or with our YOLO line
   detector (`--lines yolo --detector <best.pt>`), and straighten each one;
3. read each line with our CRNN, then join the lines from top to bottom.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from inci_lens.annotation.prepare import ANNOTATION_DIR
from inci_lens.annotation.store import ANNOTATIONS_PATH
from inci_lens.reading.baseline import ROLES, crop, reading_order, split_codes
from inci_lens.reading.crnn import CRNN, read
from inci_lens.reading.lines import preprocess
from inci_lens.reading.metrics import error_counts, rates
from inci_lens.reading.orient import upright
from inci_lens.reading.segment import split_lines

# Detector settings that find many more lines in dense paragraphs (default: 0.3 / 0.5).
PERMISSIVE = {
    "Det.thresh": 0.1,
    "Det.box_thresh": 0.1,
    "Det.limit_side_len": 1500,
    "Det.limit_type": "max",
}


def straighten(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Cut one detected line (4 corners: top-left, top-right, bottom-right, bottom-left) as a
    flat rectangle, so that a tilted line becomes horizontal."""
    top_left, top_right, _, bottom_left = quad.astype(np.float32)
    width = max(round(float(np.linalg.norm(top_right - top_left))), 1)
    height = max(round(float(np.linalg.norm(bottom_left - top_left))), 1)
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), target)
    return cv2.warpPerspective(
        image, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def order_corners(quad: np.ndarray) -> np.ndarray:
    """Put the 4 corners of a rotated rectangle (in cyclic order) as top-left, top-right,
    bottom-right, bottom-left, whatever its tilt: the text runs along the long side."""
    points = np.asarray(quad, np.float32)
    if np.linalg.norm(points[2] - points[1]) > np.linalg.norm(points[1] - points[0]):
        points = np.roll(points, -1, axis=0)  # make the first side the long one
    if points[1, 0] < points[0, 0]:
        points = np.roll(points, 2, axis=0)  # and make it run left to right
    if points[:2, 1].mean() > points[2:, 1].mean():
        points = points[::-1]  # the long side with the smaller y is the top one
    return points


class YoloLines:
    """Our text-line detector: a YOLO oriented-box model trained on synthetic paragraphs."""

    def __init__(self, model, conf: float = 0.25, imgsz: int = 960, iou: float = 0.7) -> None:
        self.model, self.conf, self.imgsz, self.iou = model, conf, imgsz, iou

    @classmethod
    def load(
        cls, weights: Path, conf: float = 0.25, imgsz: int = 960, iou: float = 0.7
    ) -> "YoloLines":
        from ultralytics import YOLO

        return cls(YOLO(str(weights)), conf, imgsz, iou)

    def corners(self, image: np.ndarray) -> np.ndarray:
        result = self.model(image, conf=self.conf, iou=self.iou, imgsz=self.imgsz, verbose=False)[0]
        if result.obb is None or len(result.obb) == 0:
            return np.zeros((0, 4, 2), np.float32)
        return np.stack([order_corners(q) for q in result.obb.xyxyxyxy.cpu().numpy()])


def detect_lines(engine, image: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Corners of every text line found by the detector, and the straightened line pictures."""
    if isinstance(engine, YoloLines):
        boxes = engine.corners(image)
        return boxes, [straighten(image, quad) for quad in boxes]
    result = engine(image, use_det=True, use_cls=False, use_rec=False)
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4, 2)), []
    boxes = np.asarray(result.boxes)
    return boxes, [straighten(image, quad) for quad in boxes]


def batch(lines: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Grey, height-32 lines padded with white on the right into one tensor."""
    prepared = [preprocess(line) for line in lines]
    widths = torch.tensor([line.shape[1] for line in prepared])
    images = torch.ones(len(prepared), 1, prepared[0].shape[0], int(widths.max()))
    for i, line in enumerate(prepared):
        images[i, 0, :, : line.shape[1]] = torch.from_numpy(line)
    return images, widths


def read_box(
    model, engine, image: np.ndarray, size: int = 32, beams: int = 1, cap: bool = False
) -> str:
    """Whole text of one cropped box. With engine=None the lines are cut with the ink profile
    (segment.split_lines) instead of the RapidOCR detector."""
    if engine is None:
        lines = split_lines(image)
        boxes = np.array([[[0, i], [1, i], [1, i + 1], [0, i + 1]] for i in range(len(lines))])
    else:
        boxes, lines = detect_lines(engine, image)
    if not lines:
        return ""
    texts: list[str] = []
    for start in range(0, len(lines), size):
        group = lines[start : start + size]
        if isinstance(model, CRNN):
            texts += read(model, *batch(group))
        else:  # a TrocrReader
            texts += model.read(group, beams=beams, cap=cap)
    return reading_order(boxes, texts)


def load_model(folder: Path):
    """The CRNN of a folder with best.pt, or the TrOCR of a folder saved by train_trocr."""
    if (folder / "config.json").exists():
        from inci_lens.reading.trocr import TrocrReader

        return TrocrReader.load(folder)
    model = CRNN()
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu"))
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="folder with best.pt (CRNN) or config.json (TrOCR)",
    )
    parser.add_argument("--split", choices=list(ROLES), default="dev")
    parser.add_argument("--beams", type=int, default=1, help="TrOCR only: candidate texts kept")
    parser.add_argument(
        "--cap", action="store_true", help="TrOCR only: limit the letters of a line by its width"
    )
    parser.add_argument(
        "--lines",
        choices=["detector", "profile", "yolo"],
        default="detector",
        help="how to cut the lines: RapidOCR detector, the ink profile, or our YOLO detector",
    )
    parser.add_argument("--detector", type=Path, help="weights of the YOLO line detector (best.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument(
        "--iou", type=float, default=0.7, help="YOLO overlap above which a box is a duplicate"
    )
    parser.add_argument(
        "--permissive",
        action="store_true",
        help="RapidOCR detector with low thresholds and large input: finds more lines",
    )
    parser.add_argument(
        "--orient",
        action="store_true",
        help="turn tall crops the way they read best before cutting the lines",
    )
    parser.add_argument("--final", action="store_true", help="required to score the test set")
    parser.add_argument("--track", action="store_true", help="log the result in MLflow")
    parser.add_argument("--output", type=Path, help="default: runs/reading/<model>_<split>.json")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("The test set is scored once per finished reader: add --final.")

    engine = None
    if args.lines == "yolo":
        if not args.detector:
            raise SystemExit("--lines yolo needs --detector <weights>.")
        engine = YoloLines.load(args.detector, args.conf, iou=args.iou)
    elif args.lines == "detector":
        from rapidocr import RapidOCR

        engine = RapidOCR(params=PERMISSIVE if args.permissive else None)
    model = load_model(args.model)
    orienter = None
    if args.orient:
        from rapidocr import RapidOCR

        orienter = RapidOCR()
    turned = 0
    done = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    items = []
    for code in split_codes(args.split):
        photo = cv2.imread(str(ANNOTATION_DIR / "photos" / f"{code}.jpg"))
        part = crop(photo, done[code]["box"])
        if orienter is not None:
            part, angle = upright(orienter, part)
            turned += angle != 0
        text = read_box(model, engine, part, beams=args.beams, cap=args.cap)
        items.append(
            {"code": code, "read": text, "truth": done[code]["text"]}
            | error_counts(done[code]["text"], text)
        )

    scores = rates(items)
    reader = args.model.parent.name if args.model.name == "best" else args.model.name
    scores.update(reader=reader, split=args.split, lines=args.lines, permissive=args.permissive)
    if args.lines == "yolo":
        scores.update(detector=args.detector.parent.name, conf=args.conf, iou=args.iou)
    if args.orient:
        scores.update(orient=True, turned=turned)
    if args.beams > 1 or args.cap:
        scores.update(beams=args.beams, cap=args.cap)
    scores.update(photos=len(items))
    scores.update(empty=sum(not item["read"] for item in items))
    print(json.dumps(scores, indent=1))
    suffix = (
        {"profile": "_profile", "yolo": "_yolo"}.get(args.lines, "")
        + ("_permissive" if args.permissive else "")
        + ("_orient" if args.orient else "")
        + (f"_beams{args.beams}" if args.beams > 1 else "")
        + ("_cap" if args.cap else "")
    )
    output = args.output or Path(f"runs/reading/{reader}_{args.split}{suffix}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"scores": scores, "items": items}, indent=1))
    print(f"written to {output}")
    if args.track:
        from inci_lens.tracking import log_evaluation

        log_evaluation(output)


if __name__ == "__main__":
    main()
