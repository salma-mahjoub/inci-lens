"""Download the ingredient list photos of the selected products.

Photos come from Open Beauty Facts and are licensed under CC BY-SA.
"""

import argparse
import csv
import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from inci_lens.data import obf
from inci_lens.data.glossary import build_known_names, clean_text, known_ratio, load_glossary

BASE_URL = "https://images.openbeautyfacts.org/images/products"
USER_AGENT = "dataset-research-script"
IMAGE_DIR = Path("data/raw/images")
MANIFEST_PATH = Path("data/processed/candidates.csv")
DELAY_SECONDS = 0.5


@dataclass(frozen=True)
class Candidate:
    """One photo and the ingredient text it is expected to show."""

    code: str
    lang: str
    width: int
    height: int
    url: str
    file: str
    text: str


def product_folder(code: str) -> str:
    """Return the folder of a product's photos."""
    # Barcodes are padded to 13 digits, then split into 3/3/3/rest folders.
    folders = re.fullmatch(r"(\d{3})(\d{3})(\d{3})(\d+)", code.zfill(13))
    if folders is None:
        raise ValueError(f"Unexpected barcode: {code!r}")
    return f"{BASE_URL}/{'/'.join(folders.groups())}"


def image_url(code: str, lang: str, rev: int) -> str:
    """Build the address of a full size ingredient photo."""
    return f"{product_folder(code)}/ingredients_{lang}.{rev}.full.jpg"


def build_candidate(product: obf.Product, known_names: frozenset[str]) -> Candidate:
    """Pick the language whose text has the most official names."""
    texts = obf.matching_texts(product)
    lang = max(sorted(texts), key=lambda key: known_ratio(texts[key], known_names))
    image = next(i for i in product["images"] if i["key"] == f"{obf.PHOTO_PREFIX}{lang}")
    return Candidate(
        code=product["code"],
        lang=lang,
        width=image["sizes"]["full"]["w"],
        height=image["sizes"]["full"]["h"],
        url=image_url(product["code"], lang, image["rev"]),
        file=f"{product['code']}_{lang}.jpg",
        text=clean_text(texts[lang]),
    )


def write_manifest(candidates: list[Candidate], path: Path = MANIFEST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(Candidate)])
        writer.writeheader()
        writer.writerows(asdict(candidate) for candidate in candidates)


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def download_image(url: str, target: Path, get: Callable[[str], bytes] = fetch) -> bool:
    """Save one photo. Return False if it was already there."""
    if target.exists():
        return False
    content = get(url)
    # Write aside then rename, so an interrupted run never leaves a truncated photo.
    partial = target.with_suffix(".part")
    partial.write_bytes(content)
    partial.replace(target)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="only download the first N photos")
    args = parser.parse_args()

    known_names = build_known_names(load_glossary())
    products = obf.select_products(obf.load_products(), known_names)[-1][1]
    candidates = [build_candidate(product, known_names) for product in products]
    write_manifest(candidates)

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    selected = candidates[: args.limit]
    failures = 0
    for number, candidate in enumerate(selected, start=1):
        try:
            if download_image(candidate.url, IMAGE_DIR / candidate.file):
                time.sleep(DELAY_SECONDS)
        except OSError as error:
            failures += 1
            print(f"failed {candidate.url}: {error}")
        if number % 100 == 0 or number == len(selected):
            print(f"{number}/{len(selected)} photos, {failures} failed")


if __name__ == "__main__":
    main()
