"""Download the photos to annotate and list the items.

The annotated set is made of the original photo of each product, as uploaded, rotated upright
as the contributor did. This is what the application will receive: a whole photo of the
package, not a crop of its ingredient list. The hand-annotated products are the "test_annotated"
set and its reserves of the frozen split.
"""

import csv
import gzip
import json
import time
from pathlib import Path

import cv2
import numpy as np

from inci_lens.data.boxes import DUMP_PATH, ingredient_photos
from inci_lens.data.images import DELAY_SECONDS, MANIFEST_PATH, download_image, product_folder
from inci_lens.data.splits import SPLIT_PATH, sha256

ANNOTATION_DIR = Path("data/annotation")
ITEMS_PATH = ANNOTATION_DIR / "items.json"
SPLITS_TO_ANNOTATE = ("test_annotated", "reserve")
TARGET = 80  # photos to annotate: the reserves only replace what is not a photo

ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate_upright(image: np.ndarray, angle: int) -> np.ndarray:
    """Apply the clockwise rotation chosen by the contributor."""
    turn = ROTATIONS.get(angle % 360)
    return image if turn is None else cv2.rotate(image, turn)


def photo_source(product: dict, lang: str) -> tuple[str, int]:
    """Return the id of the original photo behind the selected list, and its rotation."""
    for photo_lang, crop, imgid, _ in ingredient_photos(product):
        if photo_lang == lang and imgid != "None":
            try:
                angle = int(float(crop.get("angle") or 0))
            except (TypeError, ValueError):
                angle = 0
            return imgid, angle if angle % 90 == 0 else 0
    raise ValueError("No source photo recorded.")


def read_selection() -> list[dict]:
    """List the products to annotate, in the order of the frozen draw."""
    with SPLIT_PATH.open(newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["split"] in SPLITS_TO_ANNOTATE]
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as file:
        texts = {r["code"]: r["text"] for r in csv.DictReader(file)}
    for row in rows:
        if sha256(texts[row["code"]]) != row["text_sha256"]:
            raise ValueError(f"The reference text of {row['code']} no longer matches the split.")
    return sorted(
        (
            {
                "code": r["code"],
                "rank": int(r["rank"]),
                "split": r["split"],
                "lang": r["lang"],
                "text": texts[r["code"]],
            }
            for r in rows
        ),
        key=lambda item: item["rank"],
    )


def read_photo_sources(codes: set[str]) -> dict[str, dict]:
    sources: dict[str, dict] = {}
    with gzip.open(DUMP_PATH, "rt", encoding="utf-8") as file:
        for line in file:
            product = json.loads(line)
            if product.get("code") in codes:
                sources[product["code"]] = product
    return sources


def main() -> None:
    items = read_selection()
    products = read_photo_sources({item["code"] for item in items})
    (ANNOTATION_DIR / "raw").mkdir(parents=True, exist_ok=True)
    (ANNOTATION_DIR / "photos").mkdir(parents=True, exist_ok=True)

    failures = 0
    for number, item in enumerate(items, start=1):
        code = item["code"]
        try:
            imgid, angle = photo_source(products[code], item["lang"])
        except (KeyError, ValueError) as error:
            failures += 1
            print(f"no source photo for {code}: {error}")
            continue
        raw = ANNOTATION_DIR / "raw" / f"{code}.jpg"
        try:
            if download_image(f"{product_folder(code)}/{imgid}.jpg", raw):
                time.sleep(DELAY_SECONDS)
        except OSError as error:
            failures += 1
            print(f"failed {code}: {error}")
            continue
        image = cv2.imread(str(raw))
        if image is None:
            failures += 1
            print(f"unreadable photo for {code}")
            continue
        cv2.imwrite(str(ANNOTATION_DIR / "photos" / f"{code}.jpg"), rotate_upright(image, angle))
        if number % 20 == 0 or number == len(items):
            print(f"{number}/{len(items)} photos, {failures} failed")

    ITEMS_PATH.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} items in {ITEMS_PATH}")


if __name__ == "__main__":
    main()
