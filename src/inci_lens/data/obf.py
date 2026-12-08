"""Count usable hair products in the Open Beauty Facts dump."""

import re
from collections.abc import Callable
from pathlib import Path

import pyarrow.parquet as pq

from inci_lens.data.glossary import (
    build_known_names,
    clean_text,
    known_ratio,
    load_glossary,
    normalize_name,
    split_ingredients,
)

DATA_PATH = Path("data/raw/beauty.parquet")
COLUMNS = ["code", "product_name", "categories_tags", "ingredients_text", "images"]
PHOTO_PREFIX = "ingredients_"
MIN_INGREDIENTS = 5
# Share of official names below which a text is not a usable INCI list.
MIN_KNOWN_RATIO = 0.7

# Chosen from the words actually found in category tags and product names.
HAIR_PATTERN = re.compile(
    r"\bhair|\bhaar|shamp|schampo|champ[uúô]|champooing|\bchampo\b"
    r"|cheveu|capill|capilar|capilaire|capelli|\bconditioner"
)
# Matches of HAIR_PATTERN that are not hair care: hair removal, lip or cuticle conditioner...
NOT_HAIR_PATTERN = re.compile(
    r"hair remov|depilat|dépilat|épilat|enthaar|\blips?\b|cuticle|\bnails?\b|fabric"
)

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


def has_enough_ingredients(product: Product) -> bool:
    """Reject texts too short to be a real ingredient list."""
    return any(
        len(split_ingredients(t)) >= MIN_INGREDIENTS for t in matching_texts(product).values()
    )


def deduplicate(products: list[Product]) -> list[Product]:
    """Keep one product per barcode and per ingredient list."""
    seen_codes: set[str] = set()
    seen_texts: set[str] = set()
    unique = []
    for product in sorted(products, key=lambda p: p["code"]):
        texts = {normalize_name(clean_text(t)) for t in matching_texts(product).values()}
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


def is_inci_list(product: Product, known_names: frozenset[str]) -> bool:
    """Reject texts where too few items are official names (noise, translations)."""
    texts = matching_texts(product).values()
    return any(known_ratio(text, known_names) >= MIN_KNOWN_RATIO for text in texts)


def select_products(
    products: list[Product], known_names: frozenset[str]
) -> list[tuple[str, list[Product]]]:
    """Apply every step and keep the remaining products after each one."""
    steps = [("all products", products)]
    for label, keep in FILTERS:
        products = [product for product in products if keep(product)]
        steps.append((label, products))
    products = [product for product in products if is_inci_list(product, known_names)]
    steps.append((f"with >= {MIN_KNOWN_RATIO:.0%} official names", products))
    steps.append(("without duplicates", deduplicate(products)))
    return steps


def main() -> None:
    known_names = build_known_names(load_glossary())
    for label, remaining in select_products(load_products(), known_names):
        print(f"{label:<32}{len(remaining):>8}")


if __name__ == "__main__":
    main()
