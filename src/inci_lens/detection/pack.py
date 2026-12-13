"""Pack the YOLO dataset into one small zip, to upload to Google Drive for Colab.

Photos are shrunk to a maximum side: training only sees 640 px, so full resolution is wasted
upload time. Labels are fractions of the photo, so they stay valid after resizing.
"""

import argparse
import zipfile
from pathlib import Path

import cv2

from inci_lens.detection.dataset import YOLO_DIR

ARCHIVE_PATH = Path("data/yolo_colab.zip")
MAX_SIDE = 1280


def shrink(image, max_side: int = MAX_SIDE):
    """Scale the photo down so that its longer side is at most max_side (never up)."""
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return image
    return cv2.resize(image, (round(width * scale), round(height * scale)), cv2.INTER_AREA)


def pack(folder: Path = YOLO_DIR, archive: Path = ARCHIVE_PATH, max_side: int = MAX_SIDE) -> int:
    """Write the archive and return the number of photos it holds."""
    count = 0
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zipped:
        for photo in sorted((folder / "images").glob("*/*")):
            image = cv2.imread(str(photo.resolve()))
            if image is None:
                continue
            ok, encoded = cv2.imencode(
                ".jpg", shrink(image, max_side), [cv2.IMWRITE_JPEG_QUALITY, 90]
            )
            if not ok:
                continue
            split = photo.parent.name
            zipped.writestr(f"yolo/images/{split}/{photo.stem}.jpg", encoded.tobytes())
            zipped.write(
                folder / "labels" / split / f"{photo.stem}.txt",
                f"yolo/labels/{split}/{photo.stem}.txt",
            )
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-side", type=int, default=MAX_SIDE)
    args = parser.parse_args()
    count = pack(max_side=args.max_side)
    print(f"{count} photos in {ARCHIVE_PATH} ({ARCHIVE_PATH.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
