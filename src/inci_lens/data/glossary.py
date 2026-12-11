"""Official INCI names from the EU glossary, and matching of ingredient lists against them.

The glossary is the annex of Commission Implementing Decision (EU) 2025/1175, saved from
EUR-Lex as a single-file web page (MHTML).
"""

import email
import re
from collections.abc import Collection
from email import policy
from html.parser import HTMLParser
from pathlib import Path

GLOSSARY_PATH = Path("data/raw/inci_glossary_2025.mhtml")

# Not separators: the comma of "1,2-Hexanediol" and the one in "Aqua (Water, Eau)".
SEPARATOR_PATTERN = re.compile(r"(?:(?<!\d),|,(?!\d)|[;•·●])(?![^()]*\))")
# Open Beauty Facts marks allergens with <span> tags or underscores.
MARKUP_PATTERN = re.compile(r"<[^<>]*>|_")
# Common label wording that stands for an official name.
ALIASES = ("fragrance", "perfume")
HEADING_PATTERN = re.compile(r"^.*?\bingr[a-zé]*\s*:", re.IGNORECASE)
PARENTHESES_PATTERN = re.compile(r"\(([^()]*)\)")


class _TableRows(HTMLParser):
    """Collect the cell texts of every table row."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "tr":
            self.rows.append([])
        elif tag == "td":
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "td" and self._cell is not None and self.rows:
            self.rows[-1].append(" ".join("".join(self._cell).split()))
            self._cell = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def parse_glossary_html(html: str) -> list[str]:
    """Return the names of the rows made of an entry number and a name."""
    parser = _TableRows()
    parser.feed(html)
    entries = [row for row in parser.rows if len(row) == 2 and row[0].isdigit() and row[1]]
    numbers = [int(number) for number, _ in entries]
    if numbers != list(range(1, len(entries) + 1)):
        raise ValueError("Glossary entries are not numbered continuously: incomplete file?")
    return [name for _, name in entries]


def load_glossary(path: Path = GLOSSARY_PATH) -> list[str]:
    """Read the official names from the saved EUR-Lex page."""
    message = email.message_from_bytes(path.read_bytes(), policy=policy.default)
    page = next(part for part in message.walk() if part.get_content_type() == "text/html")
    return parse_glossary_html(page.get_content())


def normalize_name(name: str) -> str:
    """Ignore case, spacing and punctuation when comparing names."""
    return "".join(char for char in name.casefold() if char.isalnum())


def clean_text(text: str) -> str:
    """Remove markup and collapse whitespace: neither is printed on the label."""
    return " ".join(MARKUP_PATTERN.sub("", text).split())


def build_known_names(names: list[str]) -> frozenset[str]:
    """Normalize the official names and add the accepted aliases."""
    return frozenset(map(normalize_name, [*names, *ALIASES]))


def split_ingredients(text: str) -> list[str]:
    """Split an ingredient list into items, without its "Ingredients:" heading."""
    body = HEADING_PATTERN.sub("", clean_text(text), count=1)
    items = (part.strip(" .*") for part in SEPARATOR_PATTERN.split(body))
    return [item for item in items if any(char.isalpha() for char in item)]


def _candidates(item: str) -> list[str]:
    """Spellings to try for an item: as written, without parentheses, inside them, each synonym."""
    candidates = [item, PARENTHESES_PATTERN.sub(" ", item), *PARENTHESES_PATTERN.findall(item)]
    return candidates + [synonym for candidate in candidates for synonym in candidate.split("/")]


def is_known(item: str, known_names: Collection[str]) -> bool:
    """Match an item as written, then through its synonyms, as in "Aqua / Water (Eau)"."""
    return any(normalize_name(candidate) in known_names for candidate in _candidates(item))


def known_ratio(text: str, known_names: frozenset[str]) -> float:
    """Share of the items of a list that are official names."""
    items = split_ingredients(text)
    if not items:
        return 0.0
    return sum(is_known(item, known_names) for item in items) / len(items)
