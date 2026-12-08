"""Count usable hair products in the Open Beauty Facts dump."""

import re
from collections.abc import Callable
from pathlib import Path

import pyarrow.parquet as pq

DATA_PATH = Path("data/raw/beauty.parquet")
COLUMNS = ["code", "product_name", "categories_tags", "ingredients_text", "images"]
PHOTO_PREFIX = "ingredients_"
MIN_INGREDIENTS = 5

# Chosen from the words actually found in category tags and product names.
HAIR_PATTERN = re.compile(
    r"\bhair|\bhaar|shamp|schampo|champ[uúô]|champooing|\bchampo\b"
    r"|cheveu|capill|capilar|capilaire|capelli|\bconditioner"
)
# Matches of HAIR_PATTERN that are not hair care: hair removal, lip or cuticle conditioner...
NOT_HAIR_PATTERN = re.compile(
    r"hair remov|depilat|dépilat|épilat|enthaar|\blips?\b|cuticle|\bnails?\b|fabric"
)
# A comma between two digits belongs to a chemical name, as in "1,2-Hexanediol".
SEPARATOR_PATTERN = re.compile(r"(?<!\d),|,(?!\d)|[;•·●]")

Product = dict


def load_products(path: Path = DATA_PATH) -> list[Product]:
    """Load the needed columns as one dict per product."""
    return pq.read_table(path, columns=COLUMNS).to_pylist()


def is_hair_product(product: Product) -> bool:
    """Tell from category tags and product names whether this is a hair product."""
    tags = product["categories_tags"] or []
    names = [name["text"] or "" for name in product["product_name"] or []]
    description = " ".join([*tags, *names]).lower().replace("-", " ")
    return bool(HAIR_PATTERN.search(description)) and not NOT_HAIR_PATTERN.search(description)


def ingredient_photo_langs(product: Product) -> set[str]:
    """Return the languages that have a selected ingredient list photo."""
    return {
        image["key"].removeprefix(PHOTO_PREFIX)
        for image in product["images"] or []
        if image["key"].startswith(PHOTO_PREFIX)
    }


def matching_texts(product: Product) -> dict[str, str]:
    """Return ingredient texts whose language also has an ingredient photo."""
    photo_langs = ingredient_photo_langs(product)
    return {
        entry["lang"]: entry["text"]
        for entry in product["ingredients_text"] or []
        if entry["lang"] in photo_langs and (entry["text"] or "").strip()
    }


def count_ingredients(text: str) -> int:
    """Count the separated items of an ingredient list."""
    return sum(any(char.isalpha() for char in part) for part in SEPARATOR_PATTERN.split(text))


def has_enough_ingredients(product: Product) -> bool:
    """Reject texts too short to be a real ingredient list."""
    return any(count_ingredients(t) >= MIN_INGREDIENTS for t in matching_texts(product).values())


def normalize_text(text: str) -> str:
    """Ignore case, spacing and punctuation when comparing two lists."""
    return "".join(char for char in text.casefold() if char.isalnum())


def deduplicate(products: list[Product]) -> list[Product]:
    """Keep one product per barcode and per ingredient list."""
    seen_codes: set[str] = set()
    seen_texts: set[str] = set()
    unique = []
    for product in sorted(products, key=lambda p: p["code"]):
        texts = {normalize_text(t) for t in matching_texts(product).values()}
        if product["code"] in seen_codes or texts & seen_texts:
            continue
        seen_codes.add(product["code"])
        seen_texts |= texts
        unique.append(product)
    return unique


# Per-product filters, applied in order.
FILTERS: list[tuple[str, Callable[[Product], object]]] = [
    ("hair products", is_hair_product),
    ("with ingredient photo", ingredient_photo_langs),
    ("with text in photo language", matching_texts),
    (f"with >= {MIN_INGREDIENTS} ingredients", has_enough_ingredients),
]


def select_products(products: list[Product]) -> list[tuple[str, list[Product]]]:
    """Apply every step and keep the remaining products after each one."""
    steps = [("all products", products)]
    for label, keep in FILTERS:
        products = [product for product in products if keep(product)]
        steps.append((label, products))
    steps.append(("without duplicates", deduplicate(products)))
    return steps


def main() -> None:
    for label, remaining in select_products(load_products()):
        print(f"{label:<32}{len(remaining):>8}")


if __name__ == "__main__":
    main()
