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

INTRO_COUNT = 4  # names quoted in the first sentence
UNKNOWN_SHOWN = 6  # unrecognised items listed at most

TEXT = {
    "en": {
        "intro": (
            "This product lists {total} ingredients; {known} were recognised, among them {names}."
        ),
        "bullet": "- **{name}**: {roles}.",
        "no_role": "CosIng gives no function for: {names}.",
        "unknown": "Not recognised as official names (possibly misread): {names}.",
        "none": "No ingredient could be recognised on this label.",
        "source": (
            "Source: EU CosIng database. A function says what an ingredient can do in a product, "
            "not whether it is good or bad for you."
        ),
    },
    "fr": {
        "intro": ("Ce produit liste {total} ingrédients ; {known} ont été reconnus, dont {names}."),
        "bullet": "- **{name}** : {roles}.",
        "no_role": "CosIng ne donne pas de fonction pour : {names}.",
        "unknown": "Non reconnus comme noms officiels (peut-être mal lus) : {names}.",
        "none": "Aucun ingrédient n'a pu être reconnu sur cette étiquette.",
        "source": (
            "Source : base européenne CosIng. Une fonction dit ce qu'un ingrédient peut faire dans "
            "un produit, pas s'il est bon ou mauvais pour toi."
        ),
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
        total = len(self.described) + len(self.no_function) + len(self.unknown)
        recognised = [name for name, _ in self.described] + self.no_function
        if not recognised:
            return words["none"]
        lines = [
            words["intro"].format(
                total=total, known=len(recognised), names=", ".join(recognised[:INTRO_COUNT])
            ),
            "",
        ]
        for name, functions in self.described:
            roles = "; ".join(describe(f, language) for f in most_telling(functions))
            lines.append(words["bullet"].format(name=name, roles=roles))
        if self.no_function:
            lines += ["", words["no_role"].format(names=", ".join(self.no_function))]
        if self.unknown:
            shown = self.unknown[:UNKNOWN_SHOWN]
            more = f" (+{len(self.unknown) - len(shown)})" if len(self.unknown) > len(shown) else ""
            lines += ["", words["unknown"].format(names=", ".join(shown) + more)]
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
