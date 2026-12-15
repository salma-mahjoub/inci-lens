"""What a line reader needs, without any deep learning library: the alphabet and the image format.

A reader turns a picture of one text line into characters. It outputs one number per character,
so the alphabet fixes which characters exist: index 0 is reserved for the "blank" of the CTC loss
(the symbol the reader outputs between letters), and every character of ALPHABET gets index 1, 2...
"""

import string

import cv2
import numpy as np

# Printable ASCII (letters, digits, punctuation, space) plus the French accents and the few
# symbols seen on labels. A character outside this list is dropped from training texts.
ALPHABET = string.printable[:95] + "éèêëàâäçùûüôöîïÉÈÀÇ°µ•\u2013"
CHAR_TO_INDEX = {char: index for index, char in enumerate(ALPHABET, start=1)}
BLANK = 0
HEIGHT = 32  # every line is resized to this height, whatever its size
MAX_WIDTH = 768  # wider lines are squeezed to this width (rare: 2% of synthetic lines)


def encode(text: str) -> list[int]:
    """Characters to indices; characters outside the alphabet are left out."""
    return [CHAR_TO_INDEX[char] for char in " ".join(text.split()) if char in CHAR_TO_INDEX]


def decode(indices: list[int]) -> str:
    """Greedy CTC reading: merge repeated indices, then remove blanks."""
    text, previous = [], BLANK
    for index in indices:
        if index != previous and index != BLANK:
            text.append(ALPHABET[index - 1])
        previous = index
    return "".join(text)


def resize_line(image: np.ndarray, height: int = HEIGHT) -> np.ndarray:
    """A line picture (grey or colour) as an 8-bit grey picture of the given height (HEIGHT).

    The width keeps the proportions. Grey levels are used because the colour of the paper and
    the ink says nothing about the letters. Doing this ahead of time shrinks the training files
    a lot and gives the same result, since the training code resizes again to the same height.
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    old_height, width = image.shape
    new_width = int(np.clip(round(width * height / old_height), 8, MAX_WIDTH * height // HEIGHT))
    return cv2.resize(image, (new_width, height), interpolation=cv2.INTER_AREA)


def preprocess(image: np.ndarray) -> np.ndarray:
    """A line picture to a (HEIGHT, width) array of values between -1 (black) and 1 (white)."""
    return resize_line(image).astype(np.float32) / 127.5 - 1.0
