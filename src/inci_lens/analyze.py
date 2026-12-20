"""From the photo of a product to the plain-words answer: the whole chain in one call.

    1. find the ingredient list on the photo (detector);
    2. read it (line finder + TrOCR);
    3. match the words to the official INCI names;
    4. describe each ingredient with its CosIng functions.

The models are passed in, so the chain can be tested with small fakes. `load_analyzer` builds the
real one; the demo (`deploy/huggingface/app.py`) and the application both call it.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from inci_lens.reading.baseline import crop
from inci_lens.reading.label import LabelReading, read_label
from inci_lens.roles.answer import Answer, explain

MIN_SCORE = 0.25  # confidence below which a detected list is ignored (as in the evaluation)
MARGIN = 0.01  # share of the photo added around the box: a tight box can cut the first letters


@dataclass
class Analysis:
    box: dict | None  # the list found, as fractions of the photo (None when nothing was found)
    score: float  # confidence of the detector
    photo: np.ndarray  # the photo in RGB, with the box drawn when one was found
    reading: LabelReading | None
    answer: Answer | None

    def render(self, language: str = "fr") -> str:
        if self.answer is None:
            return NOT_FOUND[language]
        return self.answer.render(language)


NOT_FOUND = {
    "en": "No ingredient list was found on this photo. Take the photo of the back of the product, "
    "closer to the list, with good light.",
    "fr": "Aucune liste d'ingrédients n'a été trouvée sur cette photo. Photographie le dos du "
    "produit, plus près de la liste et avec une bonne lumière.",
}


class Analyzer:
    def __init__(self, detector, reader, finder, orienter, glossary, cosing, threshold: float = 90):
        self.detector, self.reader, self.finder, self.orienter = detector, reader, finder, orienter
        self.glossary, self.cosing, self.threshold = glossary, cosing, threshold

    def find_list(self, photo_bgr: np.ndarray) -> tuple[dict | None, float]:
        """The most confident box of the detector, widened by MARGIN, and its score."""
        boxes, scores = self.detector(cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2RGB))
        if len(scores) == 0 or scores.max() < MIN_SCORE:
            return None, 0.0
        best = int(np.argmax(scores))
        xmin, ymin, xmax, ymax = boxes[best]
        box = {
            "xmin": max(0.0, xmin - MARGIN),
            "ymin": max(0.0, ymin - MARGIN),
            "xmax": min(1.0, xmax + MARGIN),
            "ymax": min(1.0, ymax + MARGIN),
        }
        return box, float(scores[best])

    def analyze(self, photo_bgr: np.ndarray, beams: int = 4) -> Analysis:
        box, score = self.find_list(photo_bgr)
        outlined = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2RGB)
        if box is None:
            return Analysis(None, 0.0, outlined, None, None)
        height, width = outlined.shape[:2]
        top_left = (int(box["xmin"] * width), int(box["ymin"] * height))
        bottom_right = (int(box["xmax"] * width), int(box["ymax"] * height))
        cv2.rectangle(outlined, top_left, bottom_right, (230, 60, 60), max(2, width // 250))
        reading = read_label(
            crop(photo_bgr, box), self.reader, self.finder, self.orienter, beams=beams, cap=True
        )
        answer = explain(reading.text, self.glossary, self.cosing, self.threshold)
        return Analysis(box, score, outlined, reading, answer)


def load_analyzer(
    reader_source: str | Path = "models/trocr-base/best",
    detector_weights: Path | str = "models/rcnn-baseline/best.pt",
    device: str = "cpu",
) -> Analyzer:
    """The real chain, with the models of this project (heavy imports stay in here)."""
    from rapidocr import RapidOCR

    from inci_lens.data.glossary import load_glossary
    from inci_lens.detection.rcnn import load_detector
    from inci_lens.reading.correct import Glossary
    from inci_lens.reading.pipeline import PERMISSIVE
    from inci_lens.reading.trocr import TrocrReader
    from inci_lens.roles.cosing import Cosing

    return Analyzer(
        load_detector(detector_weights, device),
        TrocrReader.load(reader_source, device=device),
        RapidOCR(params=PERMISSIVE),
        RapidOCR(),
        Glossary(load_glossary()),
        Cosing.load(),
    )
