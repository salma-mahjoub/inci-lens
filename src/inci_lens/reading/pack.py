"""Pack the synthetic lines into one zip, to upload to Google Drive for Colab.

Thousands of small files are slow to read from Drive, so they travel as a single archive and are
unpacked on the Colab disk. Lines are stored already grey and 32 pixels high, the only size the
reader ever sees: the archive is about ten times smaller than the colour originals, and training
gives the same result.
"""

import argparse
import zipfile
from pathlib import Path

import cv2

from inci_lens.reading.lines import HEIGHT, resize_line

LINES_DIR = Path("data/synthetic_train")
ARCHIVE_PATH = Path("data/lines_colab.zip")


def pack(
    folder: Path = LINES_DIR,
    archive: Path = ARCHIVE_PATH,
    levels: list[str] | None = None,
    height: int = HEIGHT,
) -> dict[str, int]:
    """Write the archive; return the number of lines per level (one sub-folder per level)."""
    counts = {}
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zipped:
        for level in sorted(
            p
            for p in folder.iterdir()
            if (p / "labels.csv").exists() and (levels is None or p.name in levels)
        ):
            images = sorted(level.glob("*.png"))
            for image in images:
                small = resize_line(cv2.imread(str(image)), height)
                ok, encoded = cv2.imencode(".png", small)
                if not ok:
                    raise ValueError(f"Cannot encode {image}")
                zipped.writestr(f"lines/{level.name}/{image.name}", encoded.tobytes())
            zipped.write(level / "labels.csv", f"lines/{level.name}/labels.csv")
            counts[level.name] = len(images)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=Path, default=LINES_DIR)
    parser.add_argument("--output", type=Path, default=ARCHIVE_PATH)
    parser.add_argument("--levels", nargs="+", help="only these levels (default: all)")
    parser.add_argument("--height", type=int, default=HEIGHT, help="64 for TrOCR")
    args = parser.parse_args()
    counts = pack(args.folder, args.output, args.levels, args.height)
    print(f"{counts} in {args.output} ({args.output.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
