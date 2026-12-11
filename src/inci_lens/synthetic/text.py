"""Draw the text of a synthetic line.

A line is cut out of a whole list wrapped at a random width, as on a real label: it often starts
and ends in the middle of an ingredient name.
"""

import itertools
import random
import textwrap
from collections.abc import Mapping, Sequence

# Share of items taken uniformly from all official names, so that rare names are seen too.
RARE_SHARE = 0.3
HEADINGS = ("Ingredients: ", "INGREDIENTS: ", "Ingrédients : ", "Ingredientes: ", "INCI: ")
MIN_LINE_LENGTH = 8


class ItemSampler:
    """Draw items either by how often real lists use them, or among all official names."""

    def __init__(self, counts: Mapping[str, int], rare_names: Sequence[str]) -> None:
        if not counts:
            raise ValueError("The item pool is empty.")
        self._items = list(counts)
        self._cumulative = list(itertools.accumulate(counts.values()))
        self._rare_names = list(rare_names)

    def draw(self, rng: random.Random) -> str:
        if rng.random() < RARE_SHARE:
            return restyle(rng.choice(self._rare_names), rng)
        (item,) = rng.choices(self._items, cum_weights=self._cumulative)
        return item


def restyle(name: str, rng: random.Random) -> str:
    """Official names are in capitals: print half of them capitalised, as many labels do."""
    if rng.random() < 0.5:
        return name
    return " ".join(w if any(c.isdigit() for c in w) else w.capitalize() for w in name.split())


def build_paragraph(sampler: ItemSampler, rng: random.Random) -> str:
    """Join 6 to 25 items into a list, with a separator and ending used throughout."""
    items = [sampler.draw(rng) for _ in range(rng.randint(6, 25))]
    separator = rng.choices([", ", "; ", " • "], weights=[85, 5, 10])[0]
    heading = rng.choice(HEADINGS) if rng.random() < 0.15 else ""
    ending = "." if rng.random() < 0.3 else ""
    return heading + separator.join(items) + ending


def sample_line(sampler: ItemSampler, seed: int, index: int) -> str:
    """Return the text of line number `index`: the same seed always gives the same line."""
    rng = random.Random(f"text:{seed}:{index}")
    while True:
        width = rng.randint(18, 70)
        lines = textwrap.wrap(build_paragraph(sampler, rng), width, break_long_words=False)
        candidates = [line for line in lines if len(line) >= MIN_LINE_LENGTH]
        if candidates:
            return rng.choice(candidates)
