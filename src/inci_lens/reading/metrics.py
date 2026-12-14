"""Error rates between the text read by a model and the text checked by hand.

CER counts character edits (insertions, deletions, substitutions) divided by the length of the
true text; WER does the same on words. 0 is perfect, and a value above 1 is possible when the
model invents a lot of text.
"""

import unicodedata
from collections.abc import Sequence


def normalize(text: str) -> str:
    """Compare text without caring for case, accents-as-composed or spacing differences."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance, computed one row at a time."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        current = [i]
        for j, y in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def error_counts(truth: str, read: str) -> dict[str, int]:
    """Edits and reference sizes for one text, on normalised characters and words."""
    truth, read = normalize(truth), normalize(read)
    return {
        "char_edits": edit_distance(truth, read),
        "chars": len(truth),
        "word_edits": edit_distance(truth.split(), read.split()),
        "words": len(truth.split()),
    }


def rates(counts: list[dict[str, int]]) -> dict[str, float]:
    """Corpus-level CER and WER: total edits over total reference size (long texts weigh more)."""
    chars = sum(c["chars"] for c in counts)
    words = sum(c["words"] for c in counts)
    return {
        "cer": sum(c["char_edits"] for c in counts) / chars,
        "wer": sum(c["word_edits"] for c in counts) / words,
    }
