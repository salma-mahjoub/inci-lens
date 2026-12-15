import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from inci_lens.reading.crnn import CRNN  # noqa: E402
from inci_lens.reading.pipeline import batch, read_box, straighten  # noqa: E402


def test_straighten_gives_a_flat_rectangle():
    image = np.zeros((100, 200, 3), np.uint8)
    quad = np.array([[10, 20], [110, 30], [108, 50], [8, 40]], np.float32)  # tilted line
    line = straighten(image, quad)
    assert line.shape[1] > line.shape[0]
    assert abs(line.shape[1] - np.linalg.norm(quad[1] - quad[0])) <= 1


def test_batch_pads_with_white():
    short, long = np.zeros((20, 40, 3), np.uint8), np.zeros((20, 120, 3), np.uint8)
    images, widths = batch([short, long])
    assert images.shape[0] == 2 and images.shape[2] == 32
    assert widths[0] < widths[1] == images.shape[3]
    assert torch.all(images[0, 0, :, widths[0] :] == 1.0)


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def __call__(self, image, **kwargs):
        return type("Result", (), {"boxes": self.boxes})()


def test_read_box_without_lines_is_empty():
    assert read_box(CRNN(), FakeDetector(None), np.zeros((50, 50, 3), np.uint8)) == ""


def test_read_box_reads_every_line():
    image = np.full((80, 120, 3), 255, np.uint8)
    boxes = np.array(
        [[[5, 40], [100, 40], [100, 60], [5, 60]], [[5, 5], [100, 5], [100, 25], [5, 25]]]
    )
    assert isinstance(read_box(CRNN(), FakeDetector(boxes), image), str)


def test_read_box_with_the_ink_profile_needs_no_detector():
    image = np.full((90, 200, 3), 255, np.uint8)
    for y in (25, 55, 85):
        cv2.putText(image, "ABCD EFGH", (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    assert isinstance(read_box(CRNN(), None, image), str)
