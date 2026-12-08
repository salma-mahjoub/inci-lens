import pytest

from inci_lens.data.obf import (
    deduplicate,
    ingredient_photo_langs,
    is_hair_product,
    is_inci_list,
    matching_texts,
)


def make_product(code="1", name=None, tags=None, texts=None, photos=()) -> dict:
    return {
        "code": code,
        "product_name": [{"lang": "main", "text": name}] if name else None,
        "categories_tags": tags,
        "ingredients_text": [{"lang": k, "text": v} for k, v in (texts or {}).items()],
        "images": [{"key": key} for key in photos],
    }


@pytest.mark.parametrize(
    ("name", "tags", "expected"),
    [
        ("Gentle care", ["en:shampoos"], True),
        ("Après-shampooing nutrition", None, True),
        ("Champú anticaspa", None, True),
        ("Red nail polish", ["en:nail-polish"], False),
        ("Hair removal cream", ["en:hair-removal"], False),
        ("Lip conditioner", None, False),
        ("Champagne body lotion", None, False),
        (None, None, False),
    ],
)
def test_is_hair_product(name, tags, expected) -> None:
    assert is_hair_product(make_product(name=name, tags=tags)) is expected


def test_ingredient_photo_langs_ignores_other_images() -> None:
    product = make_product(photos=["1", "front_fr", "ingredients_en"])

    assert ingredient_photo_langs(product) == {"en"}


def test_matching_texts_requires_a_photo_in_the_same_language() -> None:
    product = make_product(
        texts={"main": "Aqua", "fr": "Aqua", "de": "Aqua", "en": "  "},
        photos=["ingredients_fr", "ingredients_en"],
    )

    assert matching_texts(product) == {"fr": "Aqua"}


def test_deduplicate_ignores_case_and_punctuation() -> None:
    first = make_product("1", texts={"en": "Aqua, Glycerin."}, photos=["ingredients_en"])
    same_text = make_product("2", texts={"en": "AQUA GLYCERIN"}, photos=["ingredients_en"])
    other = make_product("3", texts={"en": "Aqua, Parfum"}, photos=["ingredients_en"])

    assert deduplicate([same_text, other, first]) == [first, other]


def test_is_inci_list_rejects_a_translated_list() -> None:
    known = frozenset({"aqua", "glycerin"})
    inci = make_product(texts={"en": "Aqua, Glycerin"}, photos=["ingredients_en"])
    translated = make_product(texts={"es": "Agua, Glicerina"}, photos=["ingredients_es"])

    assert is_inci_list(inci, known)
    assert not is_inci_list(translated, known)
