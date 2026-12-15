import random

import cv2
import numpy as np
import pytest

from inci_lens.synthetic import degrade


def text_like(height: int = 60, width: int = 400) -> np.ndarray:
    image = np.full((height, width, 3), 255, np.uint8)
    cv2.putText(image, "AQUA, GLYCERIN", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return image


def sharpness(image: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


@pytest.mark.parametrize("step", [step for step, _ in degrade.PIPELINE])
def test_every_step_keeps_the_size_and_type(step) -> None:
    result = step(text_like(), random.Random(3))

    assert (result.shape, result.dtype) == ((60, 400, 3), np.uint8)


def test_the_same_seed_gives_the_same_degradation() -> None:
    first = degrade.degrade(text_like(), random.Random(7))
    second = degrade.degrade(text_like(), random.Random(7))

    assert np.array_equal(first, second)


def test_degradation_changes_the_image() -> None:
    results = [degrade.degrade(text_like(), random.Random(seed)) for seed in range(20)]

    assert sum(not np.array_equal(result, text_like()) for result in results) >= 18


def test_blur_removes_detail() -> None:
    assert sharpness(degrade.blur(text_like(), random.Random(1))) < sharpness(text_like())


def test_glare_brightens_a_dark_image() -> None:
    dark = np.full((60, 400, 3), 30, np.uint8)

    assert degrade.glare(dark, random.Random(1)).mean() > dark.mean() + 5


def test_lower_contrast_narrows_the_range() -> None:
    reduced = degrade.reduce_contrast(text_like(), random.Random(1))

    assert reduced.max() - reduced.min() < 255


def test_bend_moves_the_text_and_keeps_its_ink() -> None:
    bent = degrade.bend(text_like(), random.Random(2))

    assert not np.array_equal(bent, text_like())
    assert abs(float(bent.mean()) - float(text_like().mean())) < 10


def test_hard_pipeline_keeps_the_shape_and_changes_the_picture():
    import random

    import numpy as np

    from inci_lens.synthetic.degrade import HARD_PIPELINE, degrade

    image = np.full((40, 300, 3), 255, np.uint8)
    image[15:25, 20:280] = 0
    out = degrade(image, random.Random(1), HARD_PIPELINE)
    assert out.shape == image.shape and out.dtype == np.uint8
    assert not np.array_equal(out, image)
