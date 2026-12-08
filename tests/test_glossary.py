import pytest

from inci_lens.data.glossary import (
    build_known_names,
    known_ratio,
    parse_glossary_html,
    split_ingredients,
)

KNOWN = build_known_names(["AQUA", "GLYCERIN", "CAPRYLIC/CAPRIC TRIGLYCERIDE", "LINALOOL"])


def row(*cells: str) -> str:
    return "<tr>" + "".join(f"<td><p>{cell}</p></td>" for cell in cells) + "</tr>"


def test_parse_glossary_html_keeps_only_numbered_entries() -> None:
    html = row("Entry", "Name") + row("1", "AQUA") + row("&nbsp;", "&nbsp;") + row("2", "GLYCERIN")

    assert parse_glossary_html(html) == ["AQUA", "GLYCERIN"]


def test_parse_glossary_html_detects_a_truncated_table() -> None:
    with pytest.raises(ValueError, match="incomplete"):
        parse_glossary_html(row("1", "AQUA") + row("3", "GLYCERIN"))


def test_split_ingredients_handles_headings_markup_and_inner_commas() -> None:
    text = 'INGREDIENTS: Aqua (Water, Eau), 1,2-Hexanediol; <span class="allergen">Linalool</span>.'

    assert split_ingredients(text) == ["Aqua (Water, Eau)", "1,2-Hexanediol", "Linalool"]


@pytest.mark.parametrize(
    "item",
    ["aqua", "Water / Aqua", "Glycerin (vegetable)", "Caprylic/Capric Triglyceride", "Fragrance"],
)
def test_known_names_and_their_synonyms(item) -> None:
    assert known_ratio(item, KNOWN) == 1.0


def test_known_ratio_is_the_share_of_official_names() -> None:
    assert known_ratio("Aqua, Glicerina", KNOWN) == 0.5
    assert known_ratio("", KNOWN) == 0.0
