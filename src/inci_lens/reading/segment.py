"""Cut a box of text into lines with the ink profile, without any trained detector.

In a paragraph the lines are close together and a general text detector merges them. Here we
straighten the box, count the ink on every row, and cut where the ink is rare: between two lines.

    1. straighten the box (same angle search as in baseline.skew_angle);
    2. ink density per row, smoothed;
    3. the distance between two lines (the pitch) is the strongest repetition in that profile;
    4. cut at the valleys of the profile, keep the bands that hold ink.
"""

import itertools

import cv2
import numpy as np

from inci_lens.reading.baseline import rotate, skew_angle


def ink_mask(image: np.ndarray) -> np.ndarray:
    """1 where there is text, whatever its colour (dark on light or light on dark)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    block = max(15, (min(gray.shape) // 4) | 1)
    ink = cv2.adaptiveThreshold(
        gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blockSize=block, C=8
    )
    return ink if ink.mean() < 0.5 else 1 - ink


def smooth(values: np.ndarray, width: int) -> np.ndarray:
    kernel = np.ones(max(width, 1)) / max(width, 1)
    return np.convolve(values, kernel, mode="same")


def line_pitch(profile: np.ndarray, smallest: int = 8) -> int | None:
    """Distance in rows between two text lines, or None when the profile does not repeat."""
    centred = profile - profile.mean()
    energy = float(np.dot(centred, centred))
    if energy == 0 or len(profile) < 2 * smallest:
        return None
    correlation = np.correlate(centred, centred, mode="full")[len(profile) - 1 :] / energy
    lags = np.arange(smallest, len(profile) // 2 + 1)
    window = correlation[lags]
    peaks = [i for i in range(1, len(window) - 1) if window[i - 1] < window[i] >= window[i + 1]]
    peaks = [i for i in peaks if window[i] > 0.15]
    if not peaks:
        return None
    best = max(window[i] for i in peaks)
    first = next(i for i in peaks if window[i] >= 0.4 * best)  # the first strong repetition
    return int(lags[first])


def valleys(profile: np.ndarray, pitch: int) -> list[int]:
    """Rows where a line ends and the next begins: the lowest point between two peaks."""
    smoothed = smooth(profile, max(pitch // 6, 3))
    cuts: list[int] = []
    start = 0
    while start < len(smoothed):
        stop = min(start + int(1.5 * pitch), len(smoothed))
        if stop - start < 0.5 * pitch:
            break
        window = smoothed[start + int(0.5 * pitch) : stop]
        if len(window) == 0:
            break
        cut = start + int(0.5 * pitch) + int(np.argmin(window))
        if stop >= len(smoothed) and cut >= len(smoothed) - 1:
            break
        cuts.append(cut)
        start = cut
    return cuts


def split_lines(image: np.ndarray) -> list[np.ndarray]:
    """The text lines of a box, from top to bottom, each one as a picture."""
    straight = rotate(image, skew_angle(image)) if min(image.shape[:2]) > 40 else image
    height = straight.shape[0]
    profile = smooth(ink_mask(straight).mean(axis=1), max(height // 80, 3))
    pitch = line_pitch(profile)
    if pitch is None or height < 1.6 * pitch:
        return [straight]
    edges = [0, *valleys(profile, pitch), height]
    margin = int(0.15 * pitch)
    lines = []
    for top, bottom in itertools.pairwise(edges):
        core = ink_mask(straight[top:bottom])  # without the margin, which holds a neighbour's ink
        if bottom - top >= 0.4 * pitch and core.mean() > 0.02:
            lines.append(straight[max(top - margin, 0) : min(bottom + margin, height)])
    return lines or [straight]
