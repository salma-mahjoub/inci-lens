"""Count how ingredients are written in real product lists.

The synthetic lines imitate real spellings ("Aqua (Water)", "SODIUM LAURETH SULFATE"), so the
pool keeps the items as printed, with the number of products that use them. Products of the
frozen evaluation sets are left out, so that no test text can inspire the training data.
"""

import csv
from collections import Counter
from pathlib import Path

from inci_lens.data import obf
from inci_lens.data.glossary import (
    build_known_names,
    is_known,
    known_ratio,
    load_glossary,
    split_ingredients,
)
from inci_lens.data.splits import frozen_codes

POOL_PATH = Path("data/processed/item_pool.csv")
# An item seen in fewer products is more likely a typo than a real spelling.
MIN_PRODUCTS = 3
MAX_ITEM_LENGTH = 60


def count_items(
    products: list[obf.Product], known_names: frozenset[str], excluded: set[str]
) -> Counter[str]:
    """Count, for every item, the products whose ingredient text contains it."""
    counts: Counter[str] = Counter()
    for product in products:
        if product["code"] in excluded:
            continue
        items: set[str] = set()
        for entry in product["ingredients_text"] or []:
            text = entry["text"] or ""
            if known_ratio(text, known_names) >= obf.MIN_KNOWN_RATIO:
                items.update(split_ingredients(text))
        counts.update(
            item for item in items if len(item) <= MAX_ITEM_LENGTH and is_known(item, known_names)
        )
    return counts


def save_pool(counts: Counter[str], path: Path = POOL_PATH) -> int:
    kept = [(item, n) for item, n in counts.most_common() if n >= MIN_PRODUCTS]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["item", "products"])
        writer.writerows(kept)
    return len(kept)


def load_pool(path: Path = POOL_PATH) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as file:
        return {row["item"]: int(row["products"]) for row in csv.DictReader(file)}


def main() -> None:
    known_names = build_known_names(load_glossary())
    counts = count_items(obf.load_products(), known_names, frozen_codes())
    kept = save_pool(counts)
    print(f"{len(counts)} distinct items, {kept} used in at least {MIN_PRODUCTS} products")
    print("most common:", [item for item, _ in counts.most_common(8)])


if __name__ == "__main__":
    main()
