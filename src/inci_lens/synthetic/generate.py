"""Generate synthetic text lines at several levels of realism.

Every level uses the same texts and the same typesetting for a given index, so that comparing
two levels measures the effect of the degradation only.
"""

import argparse
import csv
import random
from pathlib import Path

import cv2

from inci_lens.data.glossary import load_glossary
from inci_lens.synthetic.pool import POOL_PATH, load_pool
from inci_lens.synthetic.render import draw_layout, find_fonts, make_image
from inci_lens.synthetic.text import ItemSampler, sample_line

OUTPUT_DIR = Path("data/synthetic")
LEVELS = ("simple", "realistic", "hard")


def contact_sheet(folder: Path, count: int = 12) -> Path:
    """Stack the first lines, each shown at every level that was generated."""
    levels = [level for level in LEVELS if (folder / level).exists()]
    rows = [
        cv2.imread(str(folder / level / f"{i:06d}.png")) for i in range(count) for level in levels
    ]
    width = max(row.shape[1] for row in rows)
    padded = [
        cv2.copyMakeBorder(
            row, 0, 6, 0, width - row.shape[1], cv2.BORDER_CONSTANT, value=(128,) * 3
        )
        for row in rows
    ]
    path = folder / "preview.png"
    cv2.imwrite(str(path), cv2.vconcat(padded))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS))
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    if not POOL_PATH.exists():
        raise SystemExit("Run `python -m inci_lens.synthetic.pool` first.")
    sampler = ItemSampler(load_pool(), load_glossary())
    fonts = find_fonts()

    for level in args.levels:
        folder = args.output / level
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "labels.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["file", "text"])
            for index in range(args.count):
                text = sample_line(sampler, args.seed, index)
                layout = draw_layout(fonts, random.Random(f"layout:{args.seed}:{index}"))
                style_rng = random.Random(f"{level}:{args.seed}:{index}")
                name = f"{index:06d}.png"
                cv2.imwrite(str(folder / name), make_image(text, layout, level, style_rng))
                writer.writerow([name, text])
        print(f"{args.count} lines in {folder}")
    print(f"preview: {contact_sheet(args.output, min(12, args.count))}")


if __name__ == "__main__":
    main()
