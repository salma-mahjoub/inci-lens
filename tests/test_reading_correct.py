from inci_lens.reading import correct

GLOSSARY = correct.Glossary(["AQUA", "SODIUM LAURETH SULFATE", "GLYCERIN", "1,2-HEXANEDIOL"])


def test_a_word_cut_at_the_end_of_a_line_is_joined() -> None:
    assert correct.split_items("Ingredients: COCA- MIDOPROPYL, AQUA") == ["COCAMIDOPROPYL", "AQUA"]


def test_a_misread_name_gets_the_official_spelling() -> None:
    assert GLOSSARY.correct("SODIUM LAURETH SULFAT") == "SODIUM LAURETH SULFATE"
    assert GLOSSARY.correct("Glycenn", threshold=70) == "GLYCERIN"


def test_known_names_and_synonyms_are_left_as_written() -> None:
    assert GLOSSARY.correct("Aqua (Water)") == "Aqua (Water)"
    assert GLOSSARY.key("Aqua (Water)") == GLOSSARY.key("AQUA")


def test_an_item_far_from_every_name_or_too_short_is_left_alone() -> None:
    assert GLOSSARY.correct("Made in France") == "Made in France"
    assert GLOSSARY.correct("Aqu") == "Aqu"


def test_counts_with_and_without_correction() -> None:
    truth, read = "AQUA, GLYCERIN, SODIUM LAURETH SULFATE", "Aqua, Glycerim, Lot 12b"

    before = correct.match_counts(truth, read, GLOSSARY)
    after = correct.match_counts(truth, read, GLOSSARY, threshold=80)

    assert before == {"found": 1, "read": 3, "expected": 3}
    assert after == {"found": 2, "read": 3, "expected": 3}


def test_an_ingredient_is_not_found_twice() -> None:
    counts = correct.match_counts("AQUA", "AQUA, AQUA", GLOSSARY)

    assert counts["found"] == 1


def test_item_rates() -> None:
    scores = correct.item_rates([{"found": 2, "read": 4, "expected": 8}])

    assert scores == {"precision": 0.5, "recall": 0.25, "f1": 1 / 3}
    assert correct.item_rates([{"found": 0, "read": 0, "expected": 3}])["f1"] == 0.0


def test_replacements_are_counted_as_right_only_when_on_the_list() -> None:
    truth = "AQUA, GLYCERIN"

    right = correct.replacement_counts(truth, "Aqua, Glycerim", GLOSSARY, 80)
    wrong = correct.replacement_counts("AQUA", "Glycerim", GLOSSARY, 80)

    assert right == (1, 1) and wrong == (1, 0)
