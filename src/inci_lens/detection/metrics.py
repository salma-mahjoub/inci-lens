"""Score a detector the same way whatever library produced the boxes.

Boxes are (xmin, ymin, xmax, ymax) as fractions of the photo: the IoU of two boxes does not
change when both axes are rescaled, so fractions give the same IoU as pixels.

mAP follows the COCO convention (101-point interpolated precision, greedy matching by score).
There is one class, so mAP is the AP of that class. Precision and recall are given at a fixed
confidence threshold, the way the application will use the detector.
"""

from dataclasses import dataclass

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
CONFIDENCE = 0.25


@dataclass
class ImageResult:
    """What a detector found on one photo, and what is really there."""

    truth: np.ndarray  # (n, 4)
    boxes: np.ndarray  # (m, 4)
    scores: np.ndarray  # (m,)


def box_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """IoU of every box of `first` with every box of `second`: shape (len(first), len(second))."""
    first, second = np.reshape(first, (-1, 4)), np.reshape(second, (-1, 4))
    top_left = np.maximum(first[:, None, :2], second[None, :, :2])
    bottom_right = np.minimum(first[:, None, 2:], second[None, :, 2:])
    inter = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_first = np.prod(first[:, 2:] - first[:, :2], axis=1)
    area_second = np.prod(second[:, 2:] - second[:, :2], axis=1)
    union = area_first[:, None] + area_second[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match(
    result: ImageResult, iou_threshold: float, min_score: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return (scores, hits) of the kept predictions, by decreasing score.

    A hit is a prediction that takes a free true box it overlaps by at least the threshold.
    Predictions are taken by decreasing score and each takes the free box it overlaps most.
    A second prediction on an already taken box is a false alarm.
    """
    order = np.argsort(-result.scores, kind="stable")
    order = order[result.scores[order] >= min_score]
    scores = result.scores[order]
    hits = np.zeros(len(order), dtype=bool)
    if len(order) == 0 or len(result.truth) == 0:
        return scores, hits
    overlaps = box_iou(result.boxes[order], result.truth)
    taken = np.zeros(len(result.truth), dtype=bool)
    for rank in range(len(order)):
        candidates = np.where(taken, -1.0, overlaps[rank])
        best = int(np.argmax(candidates))
        if candidates[best] >= iou_threshold:
            taken[best] = True
            hits[rank] = True
    return scores, hits


def average_precision(scores: np.ndarray, hits: np.ndarray, truth_count: int) -> float:
    """Area under the precision-recall curve (101-point interpolation)."""
    if truth_count == 0 or len(scores) == 0:
        return 0.0
    hits = hits[np.argsort(-scores, kind="stable")].astype(float)
    true_positives = np.cumsum(hits)
    recall = true_positives / truth_count
    precision = true_positives / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, 101)
    index = np.searchsorted(recall, points, side="left")
    found = index < len(precision)
    return float(np.sum(precision[index[found]]) / len(points))


def mean_average_precision(results: list[ImageResult], iou_threshold: float) -> float:
    matched = [match(r, iou_threshold) for r in results]
    scores = np.concatenate([m[0] for m in matched]) if matched else np.zeros(0)
    hits = np.concatenate([m[1] for m in matched]) if matched else np.zeros(0, dtype=bool)
    return average_precision(scores, hits, sum(len(r.truth) for r in results))


def precision_recall(
    results: list[ImageResult], confidence: float = CONFIDENCE, iou_threshold: float = 0.5
) -> tuple[float, float]:
    """Precision and recall counting only the predictions above the confidence threshold."""
    hits = sum(int(match(r, iou_threshold, confidence)[1].sum()) for r in results)
    kept = sum(int((r.scores >= confidence).sum()) for r in results)
    truth = sum(len(r.truth) for r in results)
    return (hits / kept if kept else 0.0), (hits / truth if truth else 0.0)


def evaluate(results: list[ImageResult], confidence: float = CONFIDENCE) -> dict[str, float]:
    """The scores reported for every detector."""
    precision, recall = precision_recall(results, confidence)
    return {
        "map50": mean_average_precision(results, 0.5),
        "map50_95": float(np.mean([mean_average_precision(results, t) for t in IOU_THRESHOLDS])),
        "precision": precision,
        "recall": recall,
        "confidence": confidence,
        "photos": len(results),
        "boxes": sum(len(r.truth) for r in results),
    }
