import random
from collections import Counter

import pytest

from inci_lens.synthetic.pool import count_items
from inci_lens.synthetic.text import MIN_LINE_LENGTH, ItemSampler, restyle, sample_line

COUNTS = {"Aqua": 1000, "Glycerin": 500, "Parfum": 10}
RARE = ["SODIUM LAURETH SULFATE", "PEG-7 GLYCERYL COCOATE"]


def test_the_same_seed_and_index_give_the_same_line() -> None:
    sampler = ItemSampler(COUNTS, RARE)

    assert sample_line(sampler, 0, 5) == sample_line(sampler, 0, 5)
    assert sample_line(sampler, 0, 5) != sample_line(sampler, 1, 5)


def test_lines_are_never_too_short() -> None:
    sampler = ItemSampler(COUNTS, RARE)

    lengths = [len(sample_line(sampler, 0, index)) for index in range(300)]

    assert min(lengths) >= MIN_LINE_LENGTH
    assert max(lengths) <= 90


def test_frequent_items_are_drawn_more_often() -> None:
    sampler = ItemSampler(COUNTS, RARE)
    rng = random.Random(0)

    drawn = Counter(sampler.draw(rng) for _ in range(5000))

    assert drawn["Aqua"] > drawn["Glycerin"] > drawn["Parfum"]
    assert any(drawn[name] for name in RARE)


def test_an_empty_pool_is_refused() -> None:
    with pytest.raises(ValueError, match="empty"):
        ItemSampler({}, RARE)


def test_restyle_keeps_numbered_names_in_capitals() -> None:
    styles = {restyle("PEG-7 GLYCERYL COCOATE", random.Random(seed)) for seed in range(30)}

    assert styles == {"PEG-7 GLYCERYL COCOATE", "PEG-7 Glyceryl Cocoate"}


def test_items_are_counted_once_per_product_and_evaluation_products_are_left_out() -> None:
    known = frozenset({"aqua", "glycerin"})

    def product(code: str, text: str) -> dict:
        return {"code": code, "ingredients_text": [{"lang": "en", "text": text}] * 2}

    counts = count_items(
        [
            product("1", "Aqua, Glycerin, Aqua"),
            product("2", "Aqua, Glycerin"),
            product("3", "Aqua, Glycerin"),
            product("4", "Eau, Glycerine"),
        ],
        known,
        excluded={"3"},
    )

    assert counts == {"Aqua": 2, "Glycerin": 2}
