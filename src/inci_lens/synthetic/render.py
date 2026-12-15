"""Draw a line of text with a font and colours, before any degradation."""

import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inci_lens.synthetic.degrade import HARD_PIPELINE, degrade

FONT_DIRS = (
    Path("/System/Library/Fonts/Supplemental"),
    Path("/System/Library/Fonts"),
    Path("/Library/Fonts"),
)
# Common label typefaces, from the fonts installed on the machine.
FONT_FILES = (
    "Arial.ttf",
    "Arial Bold.ttf",
    "Arial Narrow.ttf",
    "Arial Rounded Bold.ttf",
    "Verdana.ttf",
    "Tahoma.ttf",
    "Trebuchet MS.ttf",
    "Times New Roman.ttf",
    "Georgia.ttf",
    "Futura.ttc",
    "GillSans.ttc",
    "Helvetica.ttc",
    "HelveticaNeue.ttc",
    "Avenir.ttc",
)
RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Layout:
    """What depends on the typesetting only: it is shared by every level of degradation."""

    font_file: Path
    size: int
    pad_x: int
    pad_y: int


def find_fonts() -> list[Path]:
    found = [d / name for name in FONT_FILES for d in FONT_DIRS if (d / name).exists()]
    if not found:
        raise FileNotFoundError("None of the expected fonts is installed.")
    return found


def draw_layout(fonts: list[Path], rng: random.Random) -> Layout:
    return Layout(rng.choice(fonts), rng.randint(26, 56), rng.randint(8, 24), rng.randint(8, 18))


@lru_cache(maxsize=256)
def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


def render_text(text: str, font: ImageFont.FreeTypeFont, layout: Layout, fg: RGB, bg: RGB):
    """Return the line as a BGR image, tightly framed by the padding."""
    left, _, right, _ = font.getbbox(text)
    ascent, descent = font.getmetrics()
    size = (right - left + 2 * layout.pad_x, ascent + descent + 2 * layout.pad_y)
    canvas = Image.new("RGB", size, bg)
    ImageDraw.Draw(canvas).text((layout.pad_x - left, layout.pad_y), text, font=font, fill=fg)
    return np.asarray(canvas)[:, :, ::-1].copy()


def clean_colours() -> tuple[RGB, RGB]:
    return (20, 20, 20), (255, 255, 255)


def realistic_colours(rng: random.Random) -> tuple[RGB, RGB]:
    """Dark text on light, light on dark, or on a colour, as found on packages."""

    def shade(low: int, high: int) -> RGB:
        return (rng.randint(low, high), rng.randint(low, high), rng.randint(low, high))

    kind = rng.random()
    if kind < 0.6:
        return shade(0, 80), shade(185, 255)
    if kind < 0.8:
        return shade(190, 255), shade(0, 70)
    background = shade(40, 230)
    luminance = 0.299 * background[0] + 0.587 * background[1] + 0.114 * background[2]
    return ((0, 0, 0) if luminance > 128 else (255, 255, 255)), background


def make_image(text: str, layout: Layout, level: str, rng: random.Random):
    """Render a line at a level: "simple" is clean, "realistic" is coloured and degraded,
    "hard" is degraded more strongly."""
    font = load_font(layout.font_file, layout.size)
    if level == "simple":
        return render_text(text, font, layout, *clean_colours())
    if level == "realistic":
        fg, bg = realistic_colours(rng)
        return degrade(render_text(text, font, layout, fg, bg), rng)
    if level == "hard":
        fg, bg = realistic_colours(rng)
        return degrade(render_text(text, font, layout, fg, bg), rng, HARD_PIPELINE)
    raise ValueError(f"Unknown level: {level!r}")
