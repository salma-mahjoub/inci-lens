import json
from types import SimpleNamespace

import numpy as np

from inci_lens.payload import to_payload
from inci_lens.roles.answer import Answer
from inci_lens.roles.phrases import describe


def analysis(answer=None, text="AQUA, GLYCERIN", box=None, score=0.97):
    reading = SimpleNamespace(text=text) if answer is not None else None
    return SimpleNamespace(
        box=box, score=score, photo=np.zeros((2, 2, 3)), reading=reading, answer=answer
    )


def test_a_found_list_gives_both_languages_for_each_role() -> None:
    answer = Answer(described=[("GLYCERIN", ["HUMECTANT"])])

    payload = to_payload(analysis(answer, box={"xmin": 0.2, "ymin": 0.3, "xmax": 0.7, "ymax": 0.8}))

    assert payload["found"] is True
    assert payload["ingredients"] == [
        {
            "name": "GLYCERIN",
            "roles": [{"en": describe("HUMECTANT", "en"), "fr": describe("HUMECTANT", "fr")}],
        }
    ]
    assert payload["box"] == {"xmin": 0.2, "ymin": 0.3, "xmax": 0.7, "ymax": 0.8}


def test_unrecognised_items_are_counted_not_repeated() -> None:
    answer = Answer(unknown=["Zorglub Extract", "POUR DES CONSEILS"], described=[("AQUA", [])])

    payload = to_payload(analysis(answer, text="AQUA, Zorglub Extract"))

    assert payload["unrecognised"] == 2
    without_text = json.dumps({k: v for k, v in payload.items() if k != "text"})
    assert "Zorglub" not in without_text and "CONSEILS" not in without_text


def test_no_list_found_is_found_false_with_empty_lists() -> None:
    payload = to_payload(analysis(answer=None, text=""))

    assert payload["found"] is False
    assert payload["box"] is None
    assert payload["ingredients"] == []
    assert payload["no_function"] == []
    assert payload["unrecognised"] == 0
    assert payload["text"] == ""


def test_the_payload_is_plain_json() -> None:
    answer = Answer(described=[("AQUA", ["SOLVENT"])], no_function=["CAPRYLOYL GLYCERIN"])

    payload = to_payload(analysis(answer, score=np.float32(0.5)))

    assert json.loads(json.dumps(payload))["schema_version"] == 1
    assert payload["no_function"] == ["CAPRYLOYL GLYCERIN"]
    assert isinstance(payload["score"], float)
