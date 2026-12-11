"""Freeze the evaluation sets drawn from Open Beauty Facts.

No model is trained on these products: they only serve to tune and to evaluate the pipeline.
The result is versioned in Git and never regenerated once it exists.
"""

import csv
import hashlib
from collections import Counter
from pathlib import Path

from inci_lens.data.quality import REPORT_PATH

SPLIT_PATH = Path("splits/obf_v1.csv")
SALT = "inci-lens-v1"
# Sizes of the first sets. Every remaining product goes to "test".
SIZES = {
    "test_annotated": 80,
    # Replaces annotation candidates that are not real photos. Unused ones are test products.
    "reserve": 20,
    "validation": 200,
}
COLUMNS = ["code", "lang", "split", "rank", "url", "text_sha256"]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assign_splits(rows: list[dict], sizes: dict[str, int] = SIZES) -> list[dict]:
    """Draw the sets in a pseudo-random order that depends only on the barcodes."""
    if len({row["code"] for row in rows}) != len(rows):
        raise ValueError("A barcode appears twice: it could end up in two sets.")
    if len(rows) <= sum(sizes.values()):
        raise ValueError("Not enough products for these set sizes.")

    ordered = sorted(rows, key=lambda row: sha256(f"{SALT}:{row['code']}"))
    names = [name for name, size in sizes.items() for _ in range(size)]
    names += ["test"] * (len(ordered) - len(names))
    return [
        {
            "code": row["code"],
            "lang": row["lang"],
            "split": name,
            "rank": rank,
            # The address holds the photo revision, and the hash reveals an edited text.
            "url": row["url"],
            "text_sha256": sha256(row["text"]),
        }
        for rank, (row, name) in enumerate(zip(ordered, names, strict=True), start=1)
    ]


def frozen_codes(path: Path = SPLIT_PATH) -> set[str]:
    """Barcodes of every product kept for validation or testing."""
    with path.open(newline="", encoding="utf-8") as file:
        return {row["code"] for row in csv.DictReader(file)}


def main() -> None:
    if SPLIT_PATH.exists():
        raise SystemExit(f"{SPLIT_PATH} already exists: the sets are frozen.")
    with REPORT_PATH.open(newline="", encoding="utf-8") as file:
        usable = [row for row in csv.DictReader(file) if row["usable"] == "True"]

    split_rows = assign_splits(usable)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SPLIT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(split_rows)

    for name, count in Counter(row["split"] for row in split_rows).items():
        print(f"{name:<16}{count:>6}")


if __name__ == "__main__":
    main()
