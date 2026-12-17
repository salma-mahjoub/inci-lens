"""Find out why some photos are read badly: measure each photo, then see what predicts the error.

    uv run --extra ocr python -m inci_lens.reading.failures

For every annotated photo (the 80 test photos and the 14 spare ones) this measures the crop of
the hand-drawn box (size, tall or wide, sharpness, contrast, glare, dark background) and its
text lines (how many, how tall, how tilted), takes the error of two readers from the result files
already written by the pipeline and the baseline, and prints which measures go with the errors.
It reads existing results only: it scores nothing new on the test set.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from inci_lens.annotation.prepare import ANNOTATION_DIR
from inci_lens.annotation.store import ANNOTATIONS_PATH
from inci_lens.reading.baseline import crop, split_codes

READ_DIR = Path("runs/reading")
# The error of two readers that do not share their weaknesses, each from its finished runs.
READERS = {
    "cer_crnn": ("crnn-hard_test_permissive.json", "crnn-hard_dev_permissive.json"),
    "cer_rapidocr": ("rapidocr_test.json", "rapidocr_dev.json"),
}
MEASURES = [
    "crop_height",
    "crop_width",
    "text_height",
    "lines",
    "sharpness",
    "contrast",
    "glare",
    "dark",
    "tilt",
    "aspect",
]
WIDTH = 800  # sharpness is measured on the crop resized to this width, so that size does not count


def sharpness(grey: np.ndarray) -> float:
    """Variance of the Laplacian after resizing to a fixed width: low means blurred."""
    scale = WIDTH / grey.shape[1]
    resized = cv2.resize(grey, (WIDTH, max(round(grey.shape[0] * scale), 1)), cv2.INTER_AREA)
    return float(cv2.Laplacian(resized, cv2.CV_64F).var())


def contrast(grey: np.ndarray) -> float:
    low, high = np.percentile(grey, [5, 95])
    return float(high - low)


def glare(grey: np.ndarray) -> float:
    """Share of nearly white pixels on a crop that is not simply a white label."""
    return float((grey > 245).mean())


def line_geometry(quads: np.ndarray) -> dict[str, float]:
    """Number, height (px) and tilt (degrees) of the detected line boxes."""
    if len(quads) == 0:
        return {"lines": 0, "text_height": np.nan, "tilt": np.nan}
    along = quads[:, 1] - quads[:, 0]  # top-left to top-right
    across = quads[:, 3] - quads[:, 0]  # top-left to bottom-left
    length, thickness = np.linalg.norm(along, axis=1), np.linalg.norm(across, axis=1)
    angles = np.degrees(np.arctan2(along[:, 1], along[:, 0]))
    return {
        "lines": len(quads),
        "text_height": float(np.median(np.minimum(length, thickness))),
        "tilt": float(np.median(np.abs(angles))),
    }


def measure(image: np.ndarray, quads: np.ndarray) -> dict[str, float]:
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "crop_height": image.shape[0],
        "crop_width": image.shape[1],
        "aspect": image.shape[0] / image.shape[1],  # above 1: a tall crop, text often runs upward
        "sharpness": sharpness(grey),
        "contrast": contrast(grey),
        "glare": glare(grey),
        "dark": float(grey.mean() < 110),
        **line_geometry(quads),
    }


def reader_errors(read_dir: Path = READ_DIR) -> pd.DataFrame:
    """CER of each reader for each photo, from the saved result files (test and dev together)."""
    columns = {}
    for name, files in READERS.items():
        rows = {}
        for file in files:
            for item in json.loads((read_dir / file).read_text(encoding="utf-8"))["items"]:
                rows[item["code"]] = item["char_edits"] / max(item["chars"], 1)
        columns[name] = pd.Series(rows)
    return pd.DataFrame(columns)


def correlations(table: pd.DataFrame, target: str) -> pd.Series:
    """Spearman correlation of each measure with the error: positive means worse when higher."""
    # Pearson correlation of the ranks: pandas' own "spearman" needs SciPy, which CI has not.
    found = {m: table[[m, target]].dropna().rank().corr().iloc[0, 1] for m in MEASURES}
    return pd.Series(found).sort_values()


def good_vs_bad(table: pd.DataFrame, target: str, good=0.15, bad=0.6) -> pd.DataFrame:
    """Median of each measure for the photos read well and those read badly."""
    return pd.DataFrame(
        {
            f"good (<{good})": table.loc[table[target] < good, MEASURES].median(),
            f"bad (>{bad})": table.loc[table[target] > bad, MEASURES].median(),
        }
    ).assign(photos=lambda frame: "")


def build_table() -> pd.DataFrame:
    from rapidocr import RapidOCR

    from inci_lens.reading.pipeline import PERMISSIVE

    engine = RapidOCR(params=PERMISSIVE)
    done = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    rows = {}
    for code in split_codes("test") + split_codes("dev"):
        image = crop(cv2.imread(str(ANNOTATION_DIR / "photos" / f"{code}.jpg")), done[code]["box"])
        result = engine(image, use_det=True, use_cls=False, use_rec=False)
        quads = np.asarray(result.boxes) if result.boxes is not None else np.zeros((0, 4, 2))
        rows[code] = measure(image, quads)
    return pd.DataFrame.from_dict(rows, orient="index").join(reader_errors())


def worst_sheet(table: pd.DataFrame, target: str, count: int = 12, path: Path | None = None):
    """The crops of the worst photos side by side, to look at them."""
    done = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    tiles = []
    for code in table[target].sort_values(ascending=False).index[:count]:
        image = crop(cv2.imread(str(ANNOTATION_DIR / "photos" / f"{code}.jpg")), done[code]["box"])
        scale = 260 / max(image.shape[:2])
        tile = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        canvas = np.full((260, 260, 3), 128, np.uint8)
        canvas[: tile.shape[0], : tile.shape[1]] = tile
        cv2.putText(
            canvas,
            f"{code[-6:]} {table.loc[code, target]:.2f}",
            (4, 252),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
        tiles.append(canvas)
    rows = [cv2.hconcat(tiles[i : i + 4]) for i in range(0, len(tiles) - 3, 4)]
    sheet = cv2.vconcat(rows)
    path = path or READ_DIR / "failures_worst.jpg"
    cv2.imwrite(str(path), sheet)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=READ_DIR / "failures.csv")
    args = parser.parse_args()
    table = build_table()
    table.to_csv(args.output)
    pd.set_option("display.width", 140)
    for target in READERS:
        print(
            f"\n== {target}: mean {table[target].mean():.3f}, median {table[target].median():.3f}"
        )
        print("Spearman correlation with the error (positive = worse when higher):")
        print(correlations(table, target).round(2).to_string())
        print(good_vs_bad(table, target).drop(columns="photos").round(2).to_string())
    print(f"\nworst photos: {worst_sheet(table, 'cer_crnn')}")


if __name__ == "__main__":
    main()
