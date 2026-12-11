"""Validate and save the annotations.

An annotation is either "done" (a box around the ingredient list and the text printed on the
label) or "not_a_photo" (a screenshot or a rendering, replaced by the next reserve). Boxes are
fractions of the photo width and height, so that they do not depend on the display size.
"""

import json
from pathlib import Path

ANNOTATIONS_PATH = Path("annotations/test_annotated_v1.json")
STATUSES = ("done", "not_a_photo")
BOX_KEYS = ("xmin", "ymin", "xmax", "ymax")
MIN_BOX_SIDE = 0.01
MAX_TEXT_LENGTH = 5000


def clean_annotation(payload: object, codes: set[str]) -> dict:
    """Return the annotation to store, or raise ValueError if the payload is not acceptable."""
    if not isinstance(payload, dict):
        raise ValueError("The annotation must be an object.")
    code, status = payload.get("code"), payload.get("status")
    if code not in codes:
        raise ValueError("Unknown product.")
    if status not in STATUSES:
        raise ValueError("Unknown status.")
    if status == "not_a_photo":
        return {"code": code, "status": status, "box": None, "text": ""}

    box = payload.get("box")
    if not isinstance(box, dict) or set(box) != set(BOX_KEYS):
        raise ValueError("A box is required.")
    try:
        xmin, ymin, xmax, ymax = (float(box[key]) for key in BOX_KEYS)
    except (TypeError, ValueError) as error:
        raise ValueError("The box coordinates must be numbers.") from error
    inside = xmin >= 0 and ymin >= 0 and xmax <= 1 and ymax <= 1
    if not inside or xmax - xmin < MIN_BOX_SIDE or ymax - ymin < MIN_BOX_SIDE:
        raise ValueError("The box is outside the photo or too small.")

    text = payload.get("text")
    if not isinstance(text, str):
        raise ValueError("The text is required.")
    text = " ".join(text.split())
    if not text or len(text) > MAX_TEXT_LENGTH:
        raise ValueError("The text is empty or too long.")
    return {
        "code": code,
        "status": status,
        "box": {
            "xmin": round(xmin, 5),
            "ymin": round(ymin, 5),
            "xmax": round(xmax, 5),
            "ymax": round(ymax, 5),
        },
        "text": text,
    }


class AnnotationStore:
    """A JSON file holding the annotations by barcode, rewritten at every save."""

    def __init__(self, path: Path = ANNOTATIONS_PATH) -> None:
        self.path = path

    def load(self) -> dict[str, dict]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, annotation: dict) -> dict[str, dict]:
        annotations = self.load()
        annotations[annotation["code"]] = annotation
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write aside then rename, so that an interruption never corrupts the file.
        partial = self.path.with_suffix(".tmp")
        partial.write_text(
            json.dumps(annotations, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        partial.replace(self.path)
        return annotations
