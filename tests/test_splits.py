import csv
from collections import Counter

import pytest

from inci_lens.data.splits import SIZES, SPLIT_PATH, assign_splits

SMALL = {"test_annotated": 2, "reserve": 1, "validation": 3}


def make_rows(count: int) -> list[dict]:
    return [{"code": str(i), "lang": "en", "url": f"u{i}", "text": "Aqua"} for i in range(count)]


def test_sets_have_the_requested_sizes() -> None:
    splits = Counter(row["split"] for row in assign_splits(make_rows(10), SMALL))

    assert splits == {**SMALL, "test": 4}


def test_assignment_does_not_depend_on_input_order() -> None:
    rows = make_rows(10)

    assert assign_splits(rows, SMALL) == assign_splits(rows[::-1], SMALL)


def test_a_duplicated_barcode_is_refused() -> None:
    with pytest.raises(ValueError, match="twice"):
        assign_splits(make_rows(10) + make_rows(1), SMALL)


def test_frozen_file_matches_the_declared_sizes() -> None:
    with SPLIT_PATH.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    counts = Counter(row["split"] for row in rows)
    assert {name: counts[name] for name in SIZES} == SIZES
    assert len({row["code"] for row in rows}) == len(rows)
