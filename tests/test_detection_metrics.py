import numpy as np
import pytest

from inci_lens.detection.metrics import (
    ImageResult,
    average_precision,
    box_iou,
    evaluate,
    match,
    precision_recall,
)

BOX = [0.1, 0.1, 0.5, 0.5]
OTHER = [0.6, 0.6, 0.9, 0.9]


def image(truth, boxes, scores) -> ImageResult:
    return ImageResult(
        np.array(truth, float).reshape(-1, 4),
        np.array(boxes, float).reshape(-1, 4),
        np.array(scores, float),
    )


def test_iou_of_identical_disjoint_and_half_overlapping_boxes() -> None:
    result = box_iou(np.array([BOX]), np.array([BOX, OTHER, [0.3, 0.1, 0.7, 0.5]]))

    assert result[0, 0] == pytest.approx(1.0)
    assert result[0, 1] == 0.0
    assert result[0, 2] == pytest.approx(1 / 3)


def test_iou_does_not_change_when_axes_are_rescaled() -> None:
    first, second = np.array([[0.1, 0.1, 0.5, 0.3]]), np.array([[0.2, 0.15, 0.6, 0.4]])
    scale = np.array([1000, 400, 1000, 400])

    assert box_iou(first, second) == pytest.approx(box_iou(first * scale, second * scale))


def test_a_second_prediction_on_the_same_box_is_a_false_alarm() -> None:
    result = image([BOX], [BOX, BOX], [0.9, 0.8])

    scores, hits = match(result, 0.5)

    assert scores.tolist() == [0.9, 0.8]
    assert hits.tolist() == [True, False]


def test_a_perfect_detector_scores_one() -> None:
    scores = evaluate([image([BOX], [BOX], [0.9]), image([OTHER], [OTHER], [0.8])])

    assert scores["map50"] == pytest.approx(1.0)
    assert scores["map50_95"] == pytest.approx(1.0)
    assert scores["precision"] == scores["recall"] == 1.0


def test_a_detector_that_finds_nothing_scores_zero() -> None:
    scores = evaluate([image([BOX], [], [])])

    assert scores["map50"] == 0.0
    assert scores["precision"] == 0.0 and scores["recall"] == 0.0


def test_a_loose_box_counts_at_iou_50_but_not_at_strict_thresholds() -> None:
    loose = [0.1, 0.1, 0.5, 0.7]  # IoU 0.4/0.6 = 0.67 with BOX
    scores = evaluate([image([BOX], [loose], [0.9])])

    assert scores["map50"] == pytest.approx(1.0)
    assert 0 < scores["map50_95"] < 0.6


def test_low_confidence_predictions_do_not_count_for_precision_and_recall() -> None:
    results = [image([BOX], [BOX, OTHER], [0.9, 0.1])]

    assert precision_recall(results, confidence=0.25) == (1.0, 1.0)
    precision, recall = precision_recall(results, confidence=0.05)
    assert precision == 0.5 and recall == 1.0


def test_confident_false_alarms_lower_the_average_precision() -> None:
    # Ranking: false alarm (0.9), hit (0.8). One true box.
    assert average_precision(np.array([0.9, 0.8]), np.array([False, True]), 1) == pytest.approx(0.5)
    assert average_precision(np.array([0.9, 0.8]), np.array([True, False]), 1) == pytest.approx(1.0)


def test_missed_boxes_lower_recall_and_ap() -> None:
    scores = evaluate([image([BOX, OTHER], [BOX], [0.9])])

    assert scores["recall"] == 0.5
    assert scores["map50"] == pytest.approx(51 / 101, abs=1e-3)
