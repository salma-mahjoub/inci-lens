import random

import numpy as np
import pytest
from PIL import ImageFont

from inci_lens.synthetic.render import Layout, make_image, realistic_colours, render_text

FONT = ImageFont.load_default(size=32)
LAYOUT = Layout(font_file=None, size=32, pad_x=10, pad_y=8)  # type: ignore[arg-type]


def test_a_longer_text_gives_a_wider_image() -> None:
    short = render_text("AQUA", FONT, LAYOUT, (0, 0, 0), (255, 255, 255))
    long = render_text("AQUA, GLYCERIN, PARFUM", FONT, LAYOUT, (0, 0, 0), (255, 255, 255))

    assert long.shape[1] > short.shape[1] + 100
    assert long.shape[0] == short.shape[0]


def test_text_is_drawn_in_the_foreground_colour() -> None:
    image = render_text("AQUA", FONT, LAYOUT, (255, 0, 0), (255, 255, 255))

    # Pillow works in RGB, the image is BGR: red text has a high third channel.
    assert (image[..., 2] > 200).all()
    assert image[..., 0].min() < 100


def test_realistic_colours_stay_readable() -> None:
    for seed in range(200):
        foreground, background = realistic_colours(random.Random(seed))
        gap = abs(sum(foreground) / 3 - sum(background) / 3)
        assert gap > 45


def test_levels_share_the_size_but_not_the_pixels(monkeypatch) -> None:
    monkeypatch.setattr("inci_lens.synthetic.render.load_font", lambda path, size: FONT)

    simple = make_image("AQUA, GLYCERIN", LAYOUT, "simple", random.Random(1))
    realistic = make_image("AQUA, GLYCERIN", LAYOUT, "realistic", random.Random(1))

    assert simple.shape == realistic.shape
    assert simple.dtype == realistic.dtype == np.uint8
    assert not np.array_equal(simple, realistic)


def test_an_unknown_level_is_refused(monkeypatch) -> None:
    monkeypatch.setattr("inci_lens.synthetic.render.load_font", lambda path, size: FONT)

    with pytest.raises(ValueError, match="level"):
        make_image("AQUA", LAYOUT, "extreme", random.Random(1))
