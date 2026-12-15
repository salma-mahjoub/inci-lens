"""Make a clean line of text look like a crop from a phone photo of a curved label."""

import random
from functools import partial

import cv2
import numpy as np

Image = np.ndarray  # height x width x 3, uint8, BGR


def bend(
    image: Image,
    rng: random.Random,
    limit: float = 0.18,
    flags: int = cv2.INTER_LINEAR,
    border: int = cv2.BORDER_REPLICATE,
) -> Image:
    """Bow the line up or down, as when a label wraps around a bottle."""
    height, width = image.shape[:2]
    amplitude = rng.uniform(-limit, limit) * height
    columns = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    shift = amplitude * (columns**2 - 1 / 3)  # a parabola with a zero average
    map_x = np.tile(np.arange(width, dtype=np.float32), (height, 1))
    map_y = np.arange(height, dtype=np.float32)[:, None] + shift[None, :]
    return cv2.remap(image, map_x, map_y, flags, borderMode=border)


def rotate(
    image: Image,
    rng: random.Random,
    limit: float = 2.5,
    flags: int = cv2.INTER_LINEAR,
    border: int = cv2.BORDER_REPLICATE,
) -> Image:
    """Tilt the line by a few degrees."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-limit, limit), 1.0)
    return cv2.warpAffine(image, matrix, (width, height), flags=flags, borderMode=border)


def reduce_contrast(image: Image, rng: random.Random) -> Image:
    factor = rng.uniform(0.5, 0.9)
    return cv2.convertScaleAbs(image, alpha=factor, beta=128 * (1 - factor))


def glare(image: Image, rng: random.Random) -> Image:
    """Add a bright reflection and an uneven light."""
    height, width = image.shape[:2]
    rows, columns = np.mgrid[0:height, 0:width].astype(np.float32)
    centre_x, centre_y = rng.uniform(0, width), rng.uniform(0, height)
    spread_x, spread_y = rng.uniform(0.1, 0.5) * width, rng.uniform(0.3, 1.5) * height
    blob = np.exp(-(((columns - centre_x) / spread_x) ** 2 + ((rows - centre_y) / spread_y) ** 2))
    ramp = np.linspace(rng.uniform(-30, 30), rng.uniform(-30, 30), width, dtype=np.float32)
    light = blob * rng.uniform(60, 220) + ramp[None, :]
    return np.clip(image.astype(np.float32) + light[..., None], 0, 255).astype(np.uint8)


def blur(image: Image, rng: random.Random) -> Image:
    """Blur by defocus (Gaussian) or by camera shake (motion)."""
    if rng.random() < 0.5:
        return cv2.GaussianBlur(image, (0, 0), rng.uniform(0.6, 2.2))
    size = rng.choice((3, 5, 7, 9, 11))
    angle, centre = rng.uniform(0, np.pi), size // 2
    kernel = np.zeros((size, size), np.float32)
    start = (round(centre - np.cos(angle) * centre), round(centre - np.sin(angle) * centre))
    end = (round(centre + np.cos(angle) * centre), round(centre + np.sin(angle) * centre))
    cv2.line(kernel, start, end, 1.0, 1)
    return cv2.filter2D(image, -1, kernel / kernel.sum())


def lower_resolution(image: Image, rng: random.Random, lowest: float = 0.35) -> Image:
    """Shrink then enlarge, as for a label that is small in the photo."""
    height, width = image.shape[:2]
    factor = max(rng.uniform(lowest, 0.9), 10 / height)
    small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def add_noise(image: Image, rng: random.Random) -> Image:
    noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(1, 9), image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def compress(image: Image, rng: random.Random) -> Image:
    quality = rng.randint(20, 75)
    _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


# Each degradation and the chance of applying it, in the order of a real capture: the label
# is curved and lit, then the camera blurs it, shrinks it and saves it as a JPEG.
PIPELINE = (
    (bend, 0.5),
    (rotate, 0.7),
    (reduce_contrast, 0.4),
    (glare, 0.4),
    (blur, 0.8),
    (lower_resolution, 0.6),
    (add_noise, 0.7),
    (compress, 0.7),
)


def perspective(
    image: Image,
    rng: random.Random,
    limit: float = 0.2,
    flags: int = cv2.INTER_LINEAR,
    border: int = cv2.BORDER_REPLICATE,
) -> Image:
    """Squeeze one end of the line: the camera is not facing the label straight on."""
    height, width = image.shape[:2]
    squeeze = rng.uniform(0.0, limit) * height * rng.choice((-1, 1))
    source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    target = np.float32([[0, 0], [width, squeeze], [width, height - squeeze], [0, height]])
    matrix = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(image, matrix, (width, height), flags=flags, borderMode=border)


def neighbour_ink(image: Image, rng: random.Random) -> Image:
    """Leave a sliver of the line above or below at the edge, as a loose line detection does."""
    height, width = image.shape[:2]
    pixels = image.reshape(-1, 3).astype(np.int32)
    ink = tuple(int(v) for v in pixels[np.abs(pixels - pixels[0]).sum(axis=1).argmax()])
    strip = max(round(rng.uniform(0.06, 0.2) * height), 1)
    out = image.copy()
    rows = slice(0, strip) if rng.random() < 0.5 else slice(height - strip, height)
    columns = np.arange(width)
    dashes = (np.sin(columns / rng.uniform(2, 6)) > rng.uniform(-0.5, 0.5))[None, :]
    out[rows][np.broadcast_to(dashes, out[rows].shape[:2])] = ink
    return out


# Harder than PIPELINE: stronger bending and tilt, smaller text, a squeezed end, loose edges.
HARD_PIPELINE = (
    (partial(bend, limit=0.3), 0.7),
    (partial(rotate, limit=6.0), 0.8),
    (perspective, 0.5),
    (reduce_contrast, 0.5),
    (glare, 0.5),
    (neighbour_ink, 0.3),
    (blur, 0.85),
    (partial(lower_resolution, lowest=0.2), 0.8),
    (add_noise, 0.7),
    (compress, 0.8),
)


def degrade(image: Image, rng: random.Random, pipeline=PIPELINE) -> Image:
    for step, probability in pipeline:
        if rng.random() < probability:
            image = step(image, rng)
    return image


# Gentler geometry for a whole paragraph: a few lines of a label bend and tilt much less, in
# pixels, than one stretched line does, and the lines must stay readable one above the other.
PARAGRAPH_PIPELINE = (
    (partial(bend, limit=0.04), 0.6),
    (partial(rotate, limit=7.0), 0.8),
    (partial(perspective, limit=0.04), 0.5),
    (reduce_contrast, 0.5),
    (glare, 0.5),
    (blur, 0.7),
    (partial(lower_resolution, lowest=0.3), 0.7),
    (add_noise, 0.7),
    (compress, 0.8),
)

GEOMETRIC = (bend, rotate, perspective)


def degrade_with_mask(
    image: Image, mask: np.ndarray, rng: random.Random, pipeline=PIPELINE
) -> tuple[Image, np.ndarray]:
    """Degrade a picture and carry a label mask through the same geometry.

    The mask holds one number per labelled region (0 is the background). The steps that move
    pixels (bend, tilt, perspective) are replayed on the mask with the same random draws, without
    smoothing, so the regions follow the text; the others only touch the picture.
    """
    for step, probability in pipeline:
        if rng.random() >= probability:
            continue
        if getattr(step, "func", step) in GEOMETRIC:
            state = rng.getstate()
            image = step(image, rng)
            rng.setstate(state)
            mask = step(mask, rng, flags=cv2.INTER_NEAREST, border=cv2.BORDER_CONSTANT)
        else:
            image = step(image, rng)
    return image, mask
