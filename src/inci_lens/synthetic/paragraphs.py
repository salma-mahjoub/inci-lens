"""Generate whole paragraphs of ingredients with the position of every text line.

The text-line detector is trained on these pictures. A paragraph is typeset line by line, so the
place of every line is known exactly; the bending, tilt and perspective that make it look like a
photo are replayed on a mask, so the labels follow the text with nothing to annotate by hand.

Labels are rotated rectangles in the YOLO "oriented box" format (class, then the four corners as
fractions of the picture), because on a tilted paragraph the rectangles of neighbouring lines
overlap when drawn upright.
"""

import argparse
import random
import textwrap
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from inci_lens.data.glossary import load_glossary
from inci_lens.detection.config import write_dataset_yaml
from inci_lens.synthetic.degrade import PARAGRAPH_PIPELINE, degrade_with_mask
from inci_lens.synthetic.pool import POOL_PATH, load_pool
from inci_lens.synthetic.render import find_fonts, load_font, realistic_colours
from inci_lens.synthetic.text import ItemSampler, build_paragraph

OUTPUT_DIR = Path("data/lines_yolo")
CLASS_NAME = "line"
MIN_LINES, MAX_LINES = 3, 28
MIN_AREA = 60  # pixels: a line that the degradation pushed out of the picture is not a label
VAL_SHARE = 0.1


@dataclass(frozen=True)
class Typesetting:
    font_file: Path
    size: int
    wrap: int  # characters per line
    spacing: float  # line height, as a multiple of the font height
    centred: bool
    margin_x: int
    margin_y: int


def draw_typesetting(fonts: list[Path], rng: random.Random) -> Typesetting:
    return Typesetting(
        font_file=rng.choice(fonts),
        size=rng.randint(14, 30),
        wrap=rng.randint(22, 60),
        spacing=rng.uniform(1.0, 1.5),
        centred=rng.random() < 0.2,
        margin_x=rng.randint(10, 60),
        margin_y=rng.randint(10, 60),
    )


def wrap_lines(text: str, width: int) -> list[str]:
    lines = textwrap.wrap(text, width, break_long_words=False)
    return [line for line in lines if len(line) >= 2][:MAX_LINES]


def render_paragraph(lines: list[str], font, style: Typesetting, fg, bg):
    """Return the paragraph as a BGR picture and a mask holding the number of each line."""
    ascent, descent = font.getmetrics()
    pitch = round((ascent + descent) * style.spacing)
    widths = [font.getbbox(line)[2] for line in lines]
    width = max(widths) + 2 * style.margin_x
    height = pitch * len(lines) + 2 * style.margin_y
    canvas = Image.new("RGB", (width, height), bg)
    mask = Image.new("L", (width, height), 0)
    paint, paint_mask = ImageDraw.Draw(canvas), ImageDraw.Draw(mask)
    for number, (line, line_width) in enumerate(zip(lines, widths, strict=True), start=1):
        x = style.margin_x + ((max(widths) - line_width) // 2 if style.centred else 0)
        y = style.margin_y + (number - 1) * pitch
        paint.text((x, y), line, font=font, fill=fg)
        _, top, right, bottom = font.getbbox(line)  # the ink of this very line
        paint_mask.rectangle((x, y + top, x + right - 1, y + bottom - 1), fill=number)
    return np.asarray(canvas)[:, :, ::-1].copy(), np.asarray(mask).copy()


def corners_from_mask(mask: np.ndarray) -> list[np.ndarray]:
    """One rotated rectangle (4 x 2 corners, in pixels) for each line still in the mask."""
    found = []
    for number in range(1, int(mask.max()) + 1):
        points = cv2.findNonZero((mask == number).astype(np.uint8))
        if points is None or len(points) < MIN_AREA:
            continue
        found.append(cv2.boxPoints(cv2.minAreaRect(points)))
    return found


def label_text(corners: list[np.ndarray], shape: tuple[int, int]) -> str:
    height, width = shape
    rows = []
    for box in corners:
        fractions = np.clip(box / np.array([width, height]), 0.0, 1.0).ravel()
        rows.append("0 " + " ".join(f"{value:.6f}" for value in fractions))
    return "\n".join(rows) + "\n"


def make_paragraph(sampler: ItemSampler, fonts: list[Path], seed: int, index: int):
    """Return (picture, label text) for paragraph number `index`; the same seed repeats it."""
    rng = random.Random(f"paragraph:{seed}:{index}")
    while True:
        lines = wrap_lines(build_paragraph(sampler, rng), draw_typesetting(fonts, rng).wrap)
        if len(lines) >= MIN_LINES:
            break
    style = draw_typesetting(fonts, rng)
    lines = wrap_lines(" ".join(lines), style.wrap)
    fg, bg = realistic_colours(rng)
    font = load_font(style.font_file, style.size)
    image, mask = render_paragraph(lines, font, style, fg, bg)
    image, mask = degrade_with_mask(image, mask, rng, PARAGRAPH_PIPELINE)
    return image, label_text(corners_from_mask(mask), image.shape[:2])


def draw_preview(image: np.ndarray, label: str) -> np.ndarray:
    """Draw the labelled rectangles on a picture, to check the labels by eye."""
    out = image.copy()
    height, width = out.shape[:2]
    for row in label.splitlines():
        values = np.array(row.split()[1:], dtype=float).reshape(4, 2) * [width, height]
        cv2.polylines(out, [values.astype(np.int32)], True, (0, 0, 255), 1)
    return out


def generate(count: int, seed: int, output: Path) -> int:
    if not POOL_PATH.exists():
        raise SystemExit("Run `python -m inci_lens.synthetic.pool` first.")
    sampler = ItemSampler(load_pool(), load_glossary())
    fonts = find_fonts()
    first_val = round(count * (1 - VAL_SHARE))
    for index in range(count):
        split = "val" if index >= first_val else "train"
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True, exist_ok=True)
        image, label = make_paragraph(sampler, fonts, seed, index)
        cv2.imwrite(
            str(output / "images" / split / f"{index:06d}.jpg"),
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
        (output / "labels" / split / f"{index:06d}.txt").write_text(label, encoding="utf-8")
    write_dataset_yaml(output, [CLASS_NAME])
    return count


def pack(folder: Path, archive: Path) -> int:
    """Zip the dataset (not the previews) into one file to upload as a Kaggle dataset."""
    count = 0
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zipped:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "preview" not in path.parts:
                zipped.write(path, Path(folder.name) / path.relative_to(folder))
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--preview", type=int, default=0, help="also draw this many labelled samples"
    )
    parser.add_argument("--zip", type=Path, help="also pack the dataset into this archive")
    args = parser.parse_args()
    generate(args.count, args.seed, args.output)
    print(f"{args.count} paragraphs in {args.output}")
    if args.zip:
        print(f"{pack(args.output, args.zip)} files in {args.zip}")
    if args.preview:
        folder = args.output / "preview"
        folder.mkdir(exist_ok=True)
        for photo in sorted((args.output / "images" / "train").glob("*.jpg"))[: args.preview]:
            label = (args.output / "labels" / "train" / f"{photo.stem}.txt").read_text()
            cv2.imwrite(str(folder / photo.name), draw_preview(cv2.imread(str(photo)), label))
        print(f"labelled previews in {folder}")


if __name__ == "__main__":
    main()
