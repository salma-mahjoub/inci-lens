"""Read the text of one cropped ingredient list: the steps of the pipeline, in one call.

A crop that is taller than wide is turned upright, the text lines are found and straightened, the
reader writes each line, and the lines are joined from top to bottom. It is what the demo and the
application call; `pipeline` runs the same steps over the evaluation photos to score them.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from inci_lens.reading.baseline import reading_order
from inci_lens.reading.orient import upright
from inci_lens.reading.pipeline import detect_lines

BATCH = 32  # lines read at once


@dataclass
class LabelReading:
    text: str  # the whole list, lines joined from top to bottom
    image: np.ndarray  # the crop as read (turned upright when it needed to be)
    lines: list[tuple[np.ndarray, str]]  # corners and text of each line, in reading order
    turned: int  # degrees the crop was turned (0, 90 or 270)


def read_label(
    image: np.ndarray, reader, finder, orienter=None, beams: int = 1, cap: bool = True
) -> LabelReading:
    """Read a BGR crop with a TrOCR `reader` and a RapidOCR line `finder`.

    With an `orienter` (a RapidOCR engine) a tall crop is turned the readable way first. `cap`
    limits the letters of a line by its width, which stops the endless repetitions.
    """
    turned = 0
    if orienter is not None:
        image, turned = upright(orienter, image)
    boxes, pictures = detect_lines(finder, image)
    texts: list[str] = []
    for start in range(0, len(pictures), BATCH):
        texts += reader.read(pictures[start : start + BATCH], beams=beams, cap=cap)
    order = np.lexsort((boxes[:, :, 0].min(axis=1), boxes[:, :, 1].min(axis=1)))
    lines = [(np.asarray(boxes[i]), texts[i]) for i in order] if len(texts) else []
    return LabelReading(reading_order(boxes, texts), image, lines, turned)


def draw_lines(reading: LabelReading) -> np.ndarray:
    """The crop in RGB with each line outlined and numbered in reading order."""
    picture = cv2.cvtColor(reading.image, cv2.COLOR_BGR2RGB)
    for number, (quad, _) in enumerate(reading.lines, start=1):
        points = quad.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(picture, [points], True, (0, 150, 90), 2)
        x, y = points[0, 0]
        cv2.putText(
            picture,
            str(number),
            (int(x), int(y) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (220, 40, 40),
            2,
        )
    return picture
