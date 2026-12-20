"""The functions of cosmetic ingredients, read from a CosIng inventory export.

CosIng is the European Commission database of cosmetic ingredients. Its inventory lists, for each
INCI name, the functions the ingredient has in cosmetic products (SURFACTANT - CLEANSING,
PRESERVATIVE...). The file is a CSV with at least the columns `INCI name` and `Function`; it is not
versioned (see data/raw/cosing). A function says what an ingredient can do in a product, not that it
is good or safe.
"""

import csv
from pathlib import Path

from inci_lens.data.glossary import normalize_name

COSING_PATH = Path("data/raw/cosing/cosing_inventory.csv")
NOT_REPORTED = "NOT REPORTED"
# Wording found on labels for the entry CosIng calls PARFUM.
ALIAS_KEYS = {"fragrance": "parfum", "perfume": "parfum"}


class Cosing:
    """Functions of ingredients, looked up whatever the case and punctuation of the name."""

    def __init__(self, functions: dict[str, list[str]]) -> None:
        self._functions = functions

    @classmethod
    def load(cls, path: Path = COSING_PATH) -> "Cosing":
        functions: dict[str, list[str]] = {}
        with Path(path).open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                name = (row.get("INCI name") or "").strip()
                listed = row.get("Function") or ""
                found = [
                    f.strip() for f in listed.split(",") if f.strip() not in ("", NOT_REPORTED)
                ]
                if name and found:
                    known = functions.setdefault(normalize_name(name), [])
                    known.extend(f for f in found if f not in known)
        return cls(functions)

    def __len__(self) -> int:
        return len(self._functions)

    def functions(self, key: str) -> list[str]:
        """Functions of an ingredient given its normalised name, [] when CosIng has none."""
        return self._functions.get(ALIAS_KEYS.get(key, key), [])
