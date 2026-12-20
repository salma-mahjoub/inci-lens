import pytest

from inci_lens.reading.correct import Glossary
from inci_lens.roles import answer as roles_answer
from inci_lens.roles.cosing import Cosing
from inci_lens.roles.phrases import PHRASES, describe, most_telling

CSV = (
    "COSING Ref No,INCI name,Function\n"
    '1, GLYCERIN ,"HAIR CONDITIONING, HUMECTANT, PERFUMING, SKIN CONDITIONING"\n'
    '2,PARFUM,"FRAGRANCE, PERFUMING"\n'
    '3,PHENOXYETHANOL,"ANTIMICROBIAL, PRESERVATIVE"\n'
    "4,CAPRYLOYL GLYCERIN,NOT REPORTED\n"
    '5,SODIUM CHLORIDE,"ORAL CARE, VISCOSITY CONTROLLING"\n'
)


@pytest.fixture
def cosing(tmp_path):
    path = tmp_path / "cosing.csv"
    path.write_text(CSV, encoding="utf-8")
    return Cosing.load(path)


@pytest.fixture
def glossary():
    names = ["GLYCERIN", "PARFUM", "PHENOXYETHANOL", "CAPRYLOYL GLYCERIN", "SODIUM CHLORIDE"]
    return Glossary(names)


def test_functions_are_found_whatever_the_spelling(cosing) -> None:
    assert cosing.functions("glycerin")[0] == "HAIR CONDITIONING"
    assert cosing.functions("fragrance") == cosing.functions("parfum") == ["FRAGRANCE", "PERFUMING"]


def test_not_reported_means_no_function(cosing) -> None:
    assert cosing.functions("capryloylglycerin") == []


def test_every_function_has_french_and_english_words() -> None:
    assert all(en and fr for en, fr in PHRASES.values())
    assert describe("HUMECTANT", "fr") != describe("HUMECTANT", "en")
    assert describe("SOMETHING NEW") == "something new"


def test_most_telling_puts_hair_roles_first_and_drops_the_scent_of_a_salt() -> None:
    functions = ["PERFUMING", "SOLVENT", "HAIR CONDITIONING", "SKIN CONDITIONING", "HUMECTANT"]

    assert most_telling(functions)[0] == "HAIR CONDITIONING"
    assert "PERFUMING" not in most_telling(functions, count=5)
    assert most_telling(["PERFUMING"]) == ["PERFUMING"]  # nothing else is known


def test_two_functions_saying_the_same_are_shown_once() -> None:
    shown = most_telling(["SKIN CONDITIONING", "SKIN CONDITIONING - MISCELLANEOUS"])

    assert len(shown) == 1


def test_the_answer_sorts_ingredients_and_repeats_none(cosing, glossary) -> None:
    text = "Glycerin, Phenoxyethanol, Glycerin, Caprylyol Glycerin, Zorglub Extract"

    answer = roles_answer.explain(text, glossary, cosing)

    assert [name for name, _ in answer.described] == ["GLYCERIN", "PHENOXYETHANOL"]
    assert answer.no_function == ["CAPRYLOYL GLYCERIN"]
    assert answer.unknown == ["Zorglub Extract"]


def test_a_misread_name_is_corrected_before_the_lookup(cosing, glossary) -> None:
    answer = roles_answer.explain("Phenoxyethanoll", glossary, cosing)

    assert [name for name, _ in answer.described] == ["PHENOXYETHANOL"]


@pytest.mark.parametrize("language", ["en", "fr"])
def test_the_text_quotes_the_ingredients_and_the_source(cosing, glossary, language) -> None:
    text = roles_answer.explain("Glycerin, Sodium Chloride", glossary, cosing).render(language)

    assert "**GLYCERIN**" in text and "CosIng" in text
    assert describe("VISCOSITY CONTROLLING", language) in text
    assert describe("PERFUMING", language) not in text  # the scent listed for a salt is dropped


def test_nothing_recognised_says_so(cosing, glossary) -> None:
    assert "No ingredient" in roles_answer.explain("zzzz", glossary, cosing).render("en")


@pytest.mark.parametrize("language", ["en", "fr"])
def test_unrecognised_text_is_flagged_but_never_repeated(cosing, glossary, language) -> None:
    text = roles_answer.explain("Glycerin, Zorglub Extract", glossary, cosing).render(language)

    assert "Zorglub" not in text
    assert "GLYCERIN" in text
    assert text.count("\n\n") >= 2  # a separate note about the unrecognised items
