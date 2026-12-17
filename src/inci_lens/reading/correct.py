"""Turn the text read on a label into official INCI names, and score it ingredient by ingredient.

    uv run python -m inci_lens.reading.correct --results runs/reading/<run>_dev.json

A reader that writes "SODIUM LAURETH SULFAT" has almost read the ingredient: the closest name of
the official glossary gives it back. The read text is cut into items at the separators, and an
item that is not an official name is replaced by the closest one when they are similar enough.
The score is the share of the ingredients of the checked list that are found (recall), the share
of the found ones that are right (precision) and their harmonic mean (F1), with and without the
correction. It works on the result files of the pipeline and of the baseline.
"""

import argparse
import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from rapidfuzz import fuzz, process

from inci_lens.data.glossary import (
    ALIASES,
    load_glossary,
    normalize_name,
    spellings,
    split_ingredients,
)

THRESHOLD = 90.0  # similarity (0 to 100); high on purpose: a wrong name is worse than a missed one
MIN_LENGTH = 4  # a shorter item matches too many names to be corrected
# A word cut at the end of a printed line: "COCA- MIDOPROPYL".
HYPHENATION = re.compile(r"(?<=[^\W\d_])- (?=[^\W\d_])")


def split_items(text: str) -> list[str]:
    return split_ingredients(HYPHENATION.sub("", text))


class Glossary:
    """The official names, looked up whatever their case, spacing and punctuation."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = {normalize_name(name): name for name in [*names, *ALIASES]}
        self._keys = list(self.names)

    def key(self, item: str) -> str:
        """What two spellings of the same ingredient share: its official name when known,
        possibly through a synonym as in "Aqua (Water)", else the item itself."""
        for candidate in spellings(item):
            if normalize_name(candidate) in self.names:
                return normalize_name(candidate)
        return normalize_name(item)

    def correct(self, item: str, threshold: float = THRESHOLD) -> str:
        key = self.key(item)
        if key in self.names or len(key) < MIN_LENGTH:
            return item
        found = process.extractOne(key, self._keys, scorer=fuzz.ratio, score_cutoff=threshold)
        return self.names[found[0]] if found else item


def match_counts(truth: str, read: str, glossary: Glossary, threshold: float | None = None):
    """Ingredients found, read and expected for one list; threshold None means no correction."""
    expected = Counter(glossary.key(item) for item in split_items(truth))
    items = split_items(read)
    if threshold is not None:
        items = [glossary.correct(item, threshold) for item in items]
    got = Counter(glossary.key(item) for item in items)
    return {
        "found": sum((expected & got).values()),
        "read": len(items),
        "expected": expected.total(),
    }


def replacement_counts(truth: str, read: str, glossary: Glossary, threshold: float):
    """How many items were replaced by an official name, and how many of those names are on the
    checked list. Lowering the threshold never lowers the F1 much (the item was wrong before),
    but every wrong replacement shows the user an ingredient that is not in the product."""
    expected = Counter(glossary.key(item) for item in split_items(truth))
    replaced, right = 0, 0
    for item in split_items(read):
        fixed = glossary.correct(item, threshold)
        if fixed == item:
            continue
        replaced += 1
        if expected[glossary.key(fixed)] > 0:
            expected[glossary.key(fixed)] -= 1
            right += 1
    return replaced, right


def item_rates(counts: list[dict[str, int]]) -> dict[str, float]:
    found = sum(c["found"] for c in counts)
    precision = found / max(sum(c["read"] for c in counts), 1)
    recall = found / max(sum(c["expected"] for c in counts), 1)
    f1 = 2 * precision * recall / (precision + recall) if found else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def score_file(path: Path, glossary: Glossary, threshold: float | None) -> dict[str, float]:
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    scores = item_rates([match_counts(i["truth"], i["read"], glossary, threshold) for i in items])
    if threshold is not None:
        pairs = [replacement_counts(i["truth"], i["read"], glossary, threshold) for i in items]
        replaced, right = (sum(column) for column in zip(*pairs, strict=True))
        scores.update(replaced=replaced, replaced_right=right / max(replaced, 1))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, nargs="+", required=True, help="result JSON files")
    parser.add_argument("--threshold", type=float, nargs="+", default=[THRESHOLD])
    parser.add_argument("--final", action="store_true", help="required for test set results")
    args = parser.parse_args()
    for path in args.results:
        split = json.loads(path.read_text(encoding="utf-8"))["scores"]["split"]
        if split == "test" and not args.final:
            raise SystemExit("The test set is scored once per finished setting: add --final.")

    glossary = Glossary(load_glossary())
    for path in args.results:
        print(f"\n{path.stem}")
        for threshold in [None, *args.threshold]:
            scores = score_file(path, glossary, threshold)
            name = "as read" if threshold is None else f"corrected at {threshold:g}"
            print(f"  {name:18}" + "  ".join(f"{k} {v:.3g}" for k, v in scores.items()))


if __name__ == "__main__":
    main()
