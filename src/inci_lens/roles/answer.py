"""The answer shown to the user: what the product contains and what each ingredient is for.

    uv run python -m inci_lens.roles.answer --text "Aqua, Glycerin, Phenoxyethanol" --language en
    uv run python -m inci_lens.roles.answer --result runs/reading/<run>_dev.json --code <barcode>

The text is built only from the ingredients found on the label and their CosIng functions: nothing
is added by a language model, so every sentence can be checked against CosIng. A reader's mistakes
are limited by the correction with the official names (see `reading.correct`).
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

from inci_lens.data.glossary import load_glossary
from inci_lens.reading.correct import THRESHOLD, Glossary, split_items
from inci_lens.roles.cosing import Cosing
from inci_lens.roles.phrases import describe, most_telling

TEXT = {
    "en": {
        "intro": "This product contains {known} recognised ingredients:",
        "bullet": "- **{name}**: {roles}.",
        "no_role": "CosIng gives no function for: {names}.",
        "unknown": "Some items of the text could not be recognised.",
        "none": "No ingredient could be recognised on this label.",
        "source": "Source: EU CosIng database.",
    },
    "fr": {
        "intro": "Ce produit contient {known} ingrédients reconnus :",
        "bullet": "- **{name}** : {roles}.",
        "no_role": "CosIng ne donne pas de fonction pour : {names}.",
        "unknown": "Certains éléments du texte n'ont pas pu être reconnus.",
        "none": "Aucun ingrédient n'a pu être reconnu sur cette étiquette.",
        "source": "Source : base européenne CosIng.",
    },
}


@dataclass
class Answer:
    """The ingredients of a label sorted by what is known about them, in label order."""

    described: list[tuple[str, list[str]]] = field(default_factory=list)  # name, functions
    no_function: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)

    def render(self, language: str = "en") -> str:
        words = TEXT[language]
        recognised = [name for name, _ in self.described] + self.no_function
        if not recognised:
            return words["none"]
        lines = [words["intro"].format(known=len(recognised)), ""]
        for name, functions in self.described:
            roles = "; ".join(describe(f, language) for f in most_telling(functions))
            lines.append(words["bullet"].format(name=name, roles=roles))
        if self.no_function:
            lines += ["", words["no_role"].format(names=", ".join(self.no_function))]
        if self.unknown:
            lines += ["", words["unknown"]]
        return "\n".join([*lines, "", words["source"]])


def explain(text: str, glossary: Glossary, cosing: Cosing, threshold: float = THRESHOLD) -> Answer:
    """Sort the items of a read ingredient list: with functions, without, or not official names."""
    answer, seen = Answer(), set()
    for item in split_items(text):
        official = glossary.correct(item, threshold)
        key = glossary.key(official)
        if key in seen:
            continue
        seen.add(key)
        if key not in glossary.names:
            answer.unknown.append(item)
        elif functions := cosing.functions(key):
            answer.described.append((glossary.names[key], functions))
        else:
            answer.no_function.append(glossary.names[key])
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--text", help="the ingredient list as read")
    parser.add_argument("--result", type=Path, help="a reading result file of runs/reading")
    parser.add_argument("--code", help="the barcode of the photo to describe in --result")
    parser.add_argument("--language", choices=list(TEXT), default="fr")
    args = parser.parse_args()
    if args.text:
        text = args.text
    elif args.result and args.code:
        items = json.loads(args.result.read_text(encoding="utf-8"))["items"]
        text = next(item["read"] for item in items if item["code"] == args.code)
    else:
        parser.error("give --text, or --result with --code")
    answer = explain(text, Glossary(load_glossary()), Cosing.load())
    print(answer.render(args.language))


if __name__ == "__main__":
    main()
