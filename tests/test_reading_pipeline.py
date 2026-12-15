import types

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from inci_lens.reading import pipeline  # noqa: E402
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


def tilted_rectangle(degrees: float) -> np.ndarray:
    """Long flat rectangle (200 x 20) rotated about its centre: TL, TR, BR, BL."""
    angle = np.radians(degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    corners = np.array([[-100, -10], [100, -10], [100, 10], [-100, 10]], float)
    return corners @ rotation.T + [300, 300]


@pytest.mark.parametrize("degrees", [-8, 0, 7, 25])
@pytest.mark.parametrize("roll", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_corners_are_ordered_from_the_text_direction(degrees, roll, reverse) -> None:
    expected = tilted_rectangle(degrees)
    given = np.roll(expected, roll, axis=0)
    given = given[::-1] if reverse else given

    assert np.allclose(pipeline.order_corners(given), expected, atol=1e-3)


class FakeOutput:
    def __init__(self, corners):
        self.corners = corners

    def __len__(self):
        return len(self.corners)

    @property
    def xyxyxyxy(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self.corners, np.float32)


class FakeYolo:
    def __init__(self, corners):
        self.corners = corners
        self.calls = []

    def __call__(self, image, **options):
        self.calls.append(options)
        return [types.SimpleNamespace(obb=FakeOutput(self.corners))]


def test_the_yolo_detector_gives_straightened_lines() -> None:
    image = np.full((100, 300, 3), 255, np.uint8)
    lines = [
        np.array([[10, 60], [210, 60], [210, 80], [10, 80]]),
        np.array([[10, 10], [210, 10], [210, 30], [10, 30]]),
    ]
    detector = pipeline.YoloLines(FakeYolo(lines), conf=0.4, imgsz=640, iou=0.3)

    boxes, pictures = pipeline.detect_lines(detector, image)

    assert boxes.shape == (2, 4, 2)
    assert [picture.shape[:2] for picture in pictures] == [(20, 200), (20, 200)]
    assert detector.model.calls[0] == {"conf": 0.4, "iou": 0.3, "imgsz": 640, "verbose": False}


def test_the_yolo_detector_finding_nothing_gives_no_lines() -> None:
    detector = pipeline.YoloLines(FakeYolo(np.zeros((0, 4, 2))))

    boxes, pictures = pipeline.detect_lines(detector, np.full((50, 50, 3), 255, np.uint8))

    assert len(boxes) == 0 and pictures == []
