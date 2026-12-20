"""The answer of the demo as plain JSON, for the web app (contract `schema_version` 1).

The roles come in both languages so that the app can switch language without a new analysis.
Nothing here imports the models: it only reshapes an `inci_lens.analyze.Analysis`.
"""

from inci_lens.roles.phrases import describe, most_telling

SCHEMA_VERSION = 1


def to_payload(analysis) -> dict:
    """The JSON-ready answer: found list, box, ingredients with roles in `en` and `fr`."""
    answer = analysis.answer
    if answer is None:
        return {
            "schema_version": SCHEMA_VERSION,
            "found": False,
            "score": 0.0,
            "box": None,
            "ingredients": [],
            "no_function": [],
            "unrecognised": 0,
            "text": "",
        }
    ingredients = [
        {
            "name": name,
            "roles": [
                {"en": describe(function, "en"), "fr": describe(function, "fr")}
                for function in most_telling(functions)
            ],
        }
        for name, functions in answer.described
    ]
    box = {key: float(value) for key, value in analysis.box.items()} if analysis.box else None
    return {
        "schema_version": SCHEMA_VERSION,
        "found": True,
        "score": float(analysis.score),
        "box": box,
        "ingredients": ingredients,
        "no_function": list(answer.no_function),
        "unrecognised": len(answer.unknown),
        "text": analysis.reading.text if analysis.reading else "",
    }
