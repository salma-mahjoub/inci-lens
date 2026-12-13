"""Score a trained detector with the shared metrics, on the validation or the final test set.

    python -m inci_lens.detection.evaluate --model yolo --weights models/yolo/best.pt
    python -m inci_lens.detection.evaluate --model rcnn --weights models/rcnn/best.pt

The final test set (80 hand-annotated photos) is meant to be scored once per finished model,
after all choices are made: it needs --final.
"""

import argparse
import csv
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from inci_lens.annotation.freeze import FROZEN_PATH
from inci_lens.annotation.prepare import ANNOTATION_DIR
from inci_lens.annotation.store import ANNOTATIONS_PATH
from inci_lens.detection.dataset import YOLO_DIR
from inci_lens.detection.metrics import ImageResult, evaluate

Sample = tuple[Path, np.ndarray]  # photo, true boxes as fractions (n, 4)
Predictor = Callable[[Path], tuple[np.ndarray, np.ndarray]]  # photo -> boxes, scores


def read_yolo_boxes(path: Path) -> np.ndarray:
    """Read a YOLO label file as (xmin, ymin, xmax, ymax) fractions."""
    rows = np.loadtxt(path, ndmin=2)
    centre, size = rows[:, 1:3], rows[:, 3:5]
    return np.concatenate([centre - size / 2, centre + size / 2], axis=1)


def load_val(folder: Path = YOLO_DIR) -> list[Sample]:
    photos = sorted((folder / "images" / "val").glob("*.jpg"))
    return [(p, read_yolo_boxes(folder / "labels" / "val" / f"{p.stem}.txt")) for p in photos]


def load_test(
    frozen: Path = FROZEN_PATH,
    annotations: Path = ANNOTATIONS_PATH,
    photo_dir: Path = ANNOTATION_DIR / "photos",
) -> list[Sample]:
    """The 80 hand-annotated photos: upright photos with the box drawn by hand."""
    with frozen.open(newline="", encoding="utf-8") as file:
        codes = [row["code"] for row in csv.DictReader(file) if row["role"] == "test"]
    done = json.loads(annotations.read_text(encoding="utf-8"))
    samples = []
    for code in codes:
        box = done[code]["box"]
        truth = np.array([[box["xmin"], box["ymin"], box["xmax"], box["ymax"]]])
        samples.append((photo_dir / f"{code}.jpg", truth))
    return samples


def run(samples: list[Sample], predict: Predictor) -> list[ImageResult]:
    results = []
    for photo, truth in samples:
        boxes, scores = predict(photo)
        results.append(ImageResult(truth, np.asarray(boxes, float).reshape(-1, 4), scores))
    return results


def yolo_predictor(weights: Path, device: str) -> Predictor:
    from ultralytics import YOLO

    model = YOLO(weights)

    def predict(photo: Path) -> tuple[np.ndarray, np.ndarray]:
        boxes = model.predict(str(photo), conf=0.001, device=device, verbose=False)[0].boxes
        return boxes.xyxyn.cpu().numpy(), boxes.conf.cpu().numpy().astype(float)

    return predict


def rcnn_predictor(weights: Path, device: str, small: bool = False) -> Predictor:
    import cv2
    import torch

    from inci_lens.detection.rcnn import build_model, detect, torch_device

    device = torch_device(device)

    model = build_model(pretrained=False, small=small)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device)

    def predict(photo: Path) -> tuple[np.ndarray, np.ndarray]:
        image = cv2.cvtColor(cv2.imread(str(photo.resolve())), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255
        return detect(model, [tensor], device)[0]

    return predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=["yolo", "rcnn"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--data-dir", type=Path, default=YOLO_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--small", action="store_true", help="rcnn only: light backbone")
    parser.add_argument("--final", action="store_true", help="required to score the test set")
    args = parser.parse_args()

    if args.split == "test" and not args.final:
        raise SystemExit("The test set is scored once per finished model: add --final.")
    samples = load_val(args.data_dir) if args.split == "val" else load_test()
    if args.model == "yolo":
        predict = yolo_predictor(args.weights, args.device)
    else:
        predict = rcnn_predictor(args.weights, args.device, args.small)
    scores = evaluate(run(samples, predict))
    scores.update(model=args.model, weights=str(args.weights), split=args.split)
    output = args.weights.parent / f"scores_{args.split}.json"
    output.write_text(json.dumps(scores, indent=1), encoding="utf-8")
    print(json.dumps(scores, indent=1))
    print(f"written to {output}")


if __name__ == "__main__":
    main()
