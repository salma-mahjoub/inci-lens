import types

import numpy as np

from inci_lens.reading import orient


class FakeEngine:
    """Read more text when the picture is turned so that its bright mark is at the top left."""

    def __init__(self, upright_scores):
        self.upright_scores = list(upright_scores)
        self.calls = 0

    def __call__(self, image, **options):
        assert options == {"use_det": True, "use_cls": False, "use_rec": True}
        score = self.upright_scores[self.calls]
        self.calls += 1
        txts = ("AQUA",) if score else None
        return types.SimpleNamespace(txts=txts, scores=(score,) if score else None)


def tall() -> np.ndarray:
    image = np.zeros((40, 10, 3), np.uint8)
    image[0, 0] = 255
    return image


def test_a_wide_crop_is_left_as_it_is() -> None:
    engine = FakeEngine([])

    image, angle = orient.upright(engine, np.zeros((10, 40, 3), np.uint8))

    assert angle == 0 and image.shape == (10, 40, 3) and engine.calls == 0


def test_the_turn_that_reads_best_is_kept() -> None:
    # order of the readings: turn 90, turn 270, as it is
    image, angle = orient.upright(FakeEngine([0.3, 0.9, 0.2]), tall())

    assert angle == 270 and image.shape == (10, 40, 3)
    assert image[-1, 0].max() == 255  # a counterclockwise turn sends the top left to the bottom


def test_a_tall_column_of_upright_text_is_not_turned() -> None:
    image, angle = orient.upright(FakeEngine([0.5, 0.4, 0.9]), tall())

    assert angle == 0 and image.shape == (40, 10, 3)


def test_a_slightly_better_turn_is_not_enough() -> None:
    _, angle = orient.upright(FakeEngine([0.55, 0.1, 0.5]), tall())

    assert angle == 0


def test_a_crop_where_nothing_is_read_stays_as_it_is() -> None:
    _, angle = orient.upright(FakeEngine([0, 0, 0]), tall())

    assert angle == 0
