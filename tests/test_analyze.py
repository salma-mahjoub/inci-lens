import numpy as np
import pytest

pytest.importorskip("torch")

from inci_lens.analyze import NOT_FOUND, Analyzer
from inci_lens.reading.label import LabelReading
from inci_lens.roles.answer import Answer


def photo():
    return np.full((100, 200, 3), 255, dtype=np.uint8)


def analyzer(boxes, scores):
    detector = lambda rgb: (np.array(boxes, dtype=float).reshape(-1, 4), np.array(scores))  # noqa: E731
    return Analyzer(detector, None, None, None, None, None)


def test_the_most_confident_box_is_kept_and_widened():
    box, score = analyzer([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.9, 0.9]], [0.4, 0.8]).find_list(
        photo()
    )
    assert score == 0.8
    assert box["xmin"] < 0.2 and box["xmax"] > 0.9 - 1e-9 and box["xmax"] <= 1


def test_a_box_never_leaves_the_photo():
    box, _ = analyzer([[0.0, 0.0, 1.0, 1.0]], [0.9]).find_list(photo())
    assert (box["xmin"], box["ymin"], box["xmax"], box["ymax"]) == (0.0, 0.0, 1.0, 1.0)


def test_a_weak_detection_is_ignored_and_the_answer_says_so():
    result = analyzer([[0.1, 0.1, 0.5, 0.5]], [0.1]).analyze(photo())
    assert result.box is None and result.answer is None
    assert result.render("fr") == NOT_FOUND["fr"]


def test_the_list_found_is_read_then_described(monkeypatch):
    seen = {}

    def fake_read(image, *args, **kwargs):
        seen["shape"] = image.shape
        return LabelReading("Aqua, Glycerin", image, [], 0)

    monkeypatch.setattr("inci_lens.analyze.read_label", fake_read)
    monkeypatch.setattr("inci_lens.analyze.explain", lambda *a: Answer(described=[("AQUA", [])]))
    result = analyzer([[0.25, 0.25, 0.75, 0.75]], [0.9]).analyze(photo())
    assert result.reading.text == "Aqua, Glycerin" and result.answer.described == [("AQUA", [])]
    assert seen["shape"][0] < 100 and seen["shape"][1] < 200  # only the list was cut out
