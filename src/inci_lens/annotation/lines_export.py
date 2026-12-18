"""Turn the transcribed real lines into a training folder (pictures + labels.csv).

    uv run python -m inci_lens.annotation.lines_export

The products are split, not the lines: the lines of one product never sit on both sides, so that
the validation score tells how the reader does on labels it has never seen.
"""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import cv2

from inci_lens.annotation.lines_prepare import ITEMS_PATH, LINES_DIR
from inci_lens.annotation.lines_server import ANNOTATIONS_PATH

OUTPUT = Path("data/lines_real_train")
VALIDATION_SHARE = 0.2
LINE_HEIGHT = 64  # same as reading.trocr, which cannot be imported without torch


def split_of(product: str, share: float = VALIDATION_SHARE) -> str:
    """The same product always lands in the same split, whatever the other products are."""
    bucket = int(hashlib.sha256(product.encode()).hexdigest(), 16) % 1000
    return "val" if bucket < share * 1000 else "train"


def rows(items: list[dict], annotations: dict) -> list[dict]:
    by_code = {item["code"]: item for item in items}
    return [
        {
            "file": f"{code}.png",
            "text": answer["text"],
            "product": by_code[code]["product"],
            "split": split_of(by_code[code]["product"]),
        }
        for code, answer in sorted(annotations.items())
        if answer["status"] == "done" and code in by_code
    ]


def export(output: Path = OUTPUT) -> list[dict]:
    items = json.loads(ITEMS_PATH.read_text(encoding="utf-8"))
    annotations = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    chosen = rows(items, annotations)
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    for row in chosen:
        line = cv2.imread(str(LINES_DIR / "crops" / row["file"]), cv2.IMREAD_GRAYSCALE)
        width = max(1, round(line.shape[1] * LINE_HEIGHT / line.shape[0]))
        cv2.imwrite(str(output / row["file"]), cv2.resize(line, (width, LINE_HEIGHT)))
    with (output / "labels.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ["file", "text", "product", "split"])
        writer.writeheader()
        writer.writerows(chosen)
    return chosen


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    chosen = export()
    val = sum(row["split"] == "val" for row in chosen)
    print(f"{len(chosen)} lines in {OUTPUT} ({len(chosen) - val} train, {val} validation)")
    shutil.make_archive(str(OUTPUT), "zip", OUTPUT)
    print(f"zipped: {OUTPUT}.zip")


if __name__ == "__main__":
    main()
