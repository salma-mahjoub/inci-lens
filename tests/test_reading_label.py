from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from inci_lens.reading.label import draw_lines, read_label


class Finder:
    """Two lines, given in the wrong order: the lower one first."""

    def __call__(self, image, use_det, use_cls, use_rec):
        lower = [[10, 60], [190, 60], [190, 90], [10, 90]]
        upper = [[10, 10], [190, 10], [190, 40], [10, 40]]
        return SimpleNamespace(boxes=np.array([lower, upper], float))


class Reader:
    def __init__(self):
        self.calls = []

    def read(self, lines, beams=1, cap=False):
        self.calls.append((len(lines), beams, cap))
        return [f"line{int(line.mean())}" for line in lines]


def test_lines_are_read_and_joined_from_top_to_bottom() -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    image[:50] = 40  # the upper line is on the darker half
    image[50:] = 90
    reader = Reader()

    reading = read_label(image, reader, Finder(), beams=3)

    assert reading.text == "line40 line90"
    assert [text for _, text in reading.lines] == ["line40", "line90"]
    assert reader.calls == [(2, 3, True)]
    assert reading.turned == 0


def test_a_picture_without_lines_gives_an_empty_text() -> None:
    class Nothing:
        def __call__(self, image, use_det, use_cls, use_rec):
            return SimpleNamespace(boxes=None)

    reading = read_label(np.zeros((50, 100, 3), np.uint8), Reader(), Nothing())

    assert reading.text == "" and reading.lines == []


def test_the_drawing_has_the_size_of_the_crop() -> None:
    reading = read_label(np.zeros((100, 200, 3), np.uint8), Reader(), Finder())

    assert draw_lines(reading).shape == (100, 200, 3)
