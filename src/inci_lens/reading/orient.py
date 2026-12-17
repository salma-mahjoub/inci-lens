"""Turn a tall crop upright before reading it.

A list printed along a bottle arrives as a tall crop whose text runs upwards or downwards, and no
reader reads it sideways. For a crop taller than wide, the quarter turns are tried and the one
that RapidOCR reads best is kept: much text read with confidence means the right way up. Some
tall crops are just narrow columns of upright text, so the crop is only turned when a turn reads
clearly better than leaving it as it is.
"""

import cv2
import numpy as np

TURNS = {90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
MARGIN = 1.2  # a turn must read this much better than the crop as it is


def readability(engine, image: np.ndarray) -> float:
    """Characters read, each weighted by the confidence of its line."""
    result = engine(image, use_det=True, use_cls=False, use_rec=True)
    if result.txts is None:
        return 0.0
    return float(
        sum(score * len(text) for text, score in zip(result.txts, result.scores, strict=True))
    )


def upright(engine, image: np.ndarray, margin: float = MARGIN) -> tuple[np.ndarray, int]:
    """Return the crop turned the best way, and the turn in degrees (0, 90 or 270, clockwise)."""
    height, width = image.shape[:2]
    if height <= width:
        return image, 0
    turned = {angle: cv2.rotate(image, code) for angle, code in TURNS.items()}
    scores = {angle: readability(engine, picture) for angle, picture in turned.items()}
    best = max(scores, key=scores.get)
    if scores[best] <= margin * readability(engine, image):
        return image, 0
    return turned[best], best
