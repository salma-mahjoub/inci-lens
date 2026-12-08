import cv2
import numpy as np

from inci_lens.data.quality import MIN_SHORT_SIDE, measure


def checkerboard(height: int, width: int) -> np.ndarray:
    rows, cols = np.indices((height, width))
    return (((rows // 8 + cols // 8) % 2) * 255).astype(np.uint8)


def test_blur_lowers_sharpness() -> None:
    sharp = checkerboard(400, 600)
    blurred = cv2.GaussianBlur(sharp, (9, 9), 3)

    assert measure(blurred).sharpness < measure(sharp).sharpness / 5


def test_brightness_and_contrast_of_a_flat_image() -> None:
    quality = measure(np.full((200, 200), 40, dtype=np.uint8))

    assert (quality.brightness, quality.contrast, quality.sharpness) == (40, 0, 0)


def test_only_small_photos_are_unusable() -> None:
    assert not measure(checkerboard(MIN_SHORT_SIDE - 1, 800)).usable
    assert measure(checkerboard(MIN_SHORT_SIDE, 800)).usable


def test_short_side_is_measured_before_resizing() -> None:
    assert measure(checkerboard(1500, 3000)).short_side == 1500
