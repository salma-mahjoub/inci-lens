import cv2
import numpy as np

from inci_lens.reading.segment import ink_mask, line_pitch, split_lines


def paragraph(lines: int, dark_on_light: bool = True) -> np.ndarray:
    background, ink = (255, 0) if dark_on_light else (0, 255)
    image = np.full((40 * lines + 20, 400, 3), background, np.uint8)
    for i in range(lines):
        cv2.putText(
            image, "ABCDE FGHIJ KLMNO", (10, 45 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
            (ink,) * 3, 2,
        )  # fmt: skip
    return image


def test_ink_mask_is_the_text_whatever_its_colour():
    for dark_on_light in (True, False):
        assert 0.02 < ink_mask(paragraph(2, dark_on_light)).mean() < 0.5


def test_pitch_is_the_distance_between_lines():
    profile = ink_mask(paragraph(5)).mean(axis=1)
    assert abs(line_pitch(profile) - 40) <= 3


def test_split_finds_every_line_of_a_paragraph():
    assert len(split_lines(paragraph(4))) == 4


def test_a_single_line_stays_whole():
    assert len(split_lines(paragraph(1))) == 1
