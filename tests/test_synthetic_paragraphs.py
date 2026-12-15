import random
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFont

from inci_lens.synthetic import degrade
from inci_lens.synthetic.paragraphs import (
    Typesetting,
    corners_from_mask,
    draw_preview,
    label_text,
    render_paragraph,
    wrap_lines,
)

FONT = ImageFont.load_default(size=20)
STYLE = Typesetting(Path("unused"), 20, 30, 1.3, False, 20, 20)
LINES = ["AQUA, GLYCERIN, PARFUM", "SODIUM LAURYL SULFATE", "ALCOHOL DENAT., LIMONENE"]


def paragraph(style: Typesetting = STYLE):
    return render_paragraph(LINES, FONT, style, (0, 0, 0), (255, 255, 255))


def test_the_mask_numbers_each_line_from_top_to_bottom() -> None:
    _, mask = paragraph()

    assert sorted(set(np.unique(mask)) - {0}) == [1, 2, 3]
    rows = [np.where(mask == number)[0].mean() for number in (1, 2, 3)]
    assert rows == sorted(rows)


def test_each_line_mask_covers_the_ink_of_its_line() -> None:
    image, mask = paragraph()
    dark = image.max(axis=2) < 128

    assert dark.sum() > 0
    assert (dark & (mask == 0)).sum() == 0  # no ink outside a labelled line


def test_wrapping_cuts_long_text_into_lines_of_the_given_width() -> None:
    lines = wrap_lines("AQUA, " * 40, 30)

    assert len(lines) > 3
    assert all(len(line) <= 30 for line in lines)


def test_a_bent_tilted_paragraph_keeps_its_labels_on_the_text() -> None:
    image, mask = paragraph()
    pipeline = ((degrade.rotate, 1.0), (degrade.bend, 1.0), (degrade.perspective, 1.0))
    moved, moved_mask = degrade.degrade_with_mask(image, mask, random.Random(4), pipeline)

    assert moved_mask.shape == mask.shape
    assert not np.array_equal(moved, image)
    dark = moved.max(axis=2) < 100
    assert (dark & (moved_mask > 0)).sum() / dark.sum() > 0.9
    assert len(corners_from_mask(moved_mask)) == 3


def test_the_mask_follows_the_same_geometry_whatever_the_picture_steps() -> None:
    image, mask = paragraph()
    geometric = ((degrade.rotate, 1.0),)
    blurred = ((degrade.rotate, 1.0), (degrade.blur, 1.0), (degrade.add_noise, 1.0))
    _, first = degrade.degrade_with_mask(image, mask, random.Random(1), geometric)
    _, second = degrade.degrade_with_mask(image, mask, random.Random(1), blurred)

    assert np.array_equal(first, second)


def test_labels_are_four_corners_as_fractions_of_the_picture() -> None:
    _, mask = paragraph()
    text = label_text(corners_from_mask(mask), mask.shape)

    rows = [row.split() for row in text.splitlines()]
    assert len(rows) == 3
    assert all(row[0] == "0" and len(row) == 9 for row in rows)
    assert all(0.0 <= float(value) <= 1.0 for row in rows for value in row[1:])


def test_a_line_pushed_out_of_the_picture_is_dropped() -> None:
    mask = np.zeros((50, 200), np.uint8)
    mask[10:20, 10:100] = 1
    mask[30, 5] = 2  # a single pixel is what is left of the second line

    assert len(corners_from_mask(mask)) == 1


def test_the_preview_draws_the_rectangles() -> None:
    image, mask = paragraph()
    drawn = draw_preview(image, label_text(corners_from_mask(mask), mask.shape))

    assert drawn.shape == image.shape
    assert not np.array_equal(drawn, image)
    assert cv2.countNonZero((drawn[..., 2] > 200) & (drawn[..., 0] < 50)) > 0  # red lines
