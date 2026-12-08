"""Measure the quality of the downloaded photos and drop the unreadable ones.

Only size excludes a photo. On the real photos, a low Laplacian variance often meant a plain
background rather than blur, and a low or high brightness meant light-on-dark or dark-on-light
labels. These measures are recorded to analyse robustness later.
"""

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from inci_lens.data.images import IMAGE_DIR, MANIFEST_PATH

REPORT_PATH = Path("data/processed/quality.csv")
# Sharpness depends on resolution, so photos are compared at a common size.
REFERENCE_SIDE = 1000
# Below this, lines of an ingredient list are only a few pixels high.
MIN_SHORT_SIDE = 150


@dataclass(frozen=True)
class Quality:
    short_side: int
    sharpness: float
    brightness: float
    contrast: float

    @property
    def usable(self) -> bool:
        return self.short_side >= MIN_SHORT_SIDE


def measure(gray: np.ndarray) -> Quality:
    """Measure a grayscale photo."""
    height, width = gray.shape
    scale = REFERENCE_SIDE / max(height, width)
    resized = gray
    if scale < 1:
        resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return Quality(
        short_side=min(height, width),
        # Variance of the Laplacian: sharp edges give strong second derivatives.
        sharpness=round(float(cv2.Laplacian(resized, cv2.CV_64F).var()), 1),
        brightness=round(float(resized.mean()), 1),
        contrast=round(float(resized.std()), 1),
    )


def main() -> None:
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as file:
        candidates = list(csv.DictReader(file))

    rows, missing = [], 0
    for candidate in candidates:
        path = IMAGE_DIR / candidate["file"]
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
        if gray is None:
            missing += 1
            continue
        quality = measure(gray)
        rows.append({**candidate, **asdict(quality), "usable": quality.usable})

    if not rows:
        raise SystemExit("No photo found: run inci_lens.data.images first.")
    with REPORT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'candidates':<24}{len(candidates):>8}")
    print(f"{'missing or unreadable':<24}{missing:>8}")
    print(f"{'too small':<24}{sum(not row['usable'] for row in rows):>8}")
    print(f"{'usable':<24}{sum(row['usable'] for row in rows):>8}")


if __name__ == "__main__":
    main()
