import types

import numpy as np

from inci_lens.detection import pseudo_lines as pseudo


def line(top: float, left: float = 10, width: float = 300, height: float = 20) -> np.ndarray:
    return np.array(
        [[left, top], [left + width, top], [left + width, top + height], [left, top + height]],
        np.float32,
    )


def column(count: int = 5, pitch: float = 30) -> np.ndarray:
    return np.stack([line(10 + i * pitch) for i in range(count)])


class FakeEngine:
    def __init__(self, quads, scores):
        self.result = types.SimpleNamespace(boxes=quads, scores=scores)

    def __call__(self, image, **options):
        assert options == {"use_det": True, "use_cls": False, "use_rec": True}
        return self.result


def test_the_crop_follows_the_box_with_a_small_margin() -> None:
    image = np.zeros((200, 400, 3), np.uint8)

    part = pseudo.crop_box(image, "0 0.5 0.5 0.5 0.5")

    assert part.shape[:2] == (108, 216)


def test_the_crop_stays_inside_the_photo() -> None:
    image = np.zeros((100, 100, 3), np.uint8)

    assert pseudo.crop_box(image, "0 0.5 0.5 1.0 1.0").shape[:2] == (100, 100)


def test_a_regular_list_of_lines_is_kept() -> None:
    assert len(pseudo.keep_quads(column())) == 5


def test_too_few_lines_make_the_crop_unusable() -> None:
    assert pseudo.keep_quads(column(3)) is None


def test_overlapping_boxes_make_the_crop_unusable() -> None:
    quads = column()
    quads[2] = line(10 + 1 * 30 + 5)  # lies on top of the second line

    assert pseudo.keep_quads(quads) is None


def test_boxes_that_are_not_flat_lines_make_the_crop_unusable() -> None:
    squares = np.stack([line(10 + i * 40, width=25, height=25) for i in range(5)])

    assert pseudo.keep_quads(squares) is None


def test_lines_of_very_different_heights_make_the_crop_unusable() -> None:
    quads = np.stack(
        [line(0, height=10), line(40, height=60), line(120, height=10), line(150, height=70)]
    )

    assert pseudo.keep_quads(quads) is None


def test_a_confident_reading_gives_normalised_corners() -> None:
    image = np.zeros((200, 400, 3), np.uint8)
    engine = FakeEngine(column(), np.full(5, 0.95))

    label = pseudo.pseudo_label(engine, image)

    rows = label.splitlines()
    assert len(rows) == 5 and all(len(row.split()) == 9 for row in rows)
    assert all(0.0 <= float(v) <= 1.0 for row in rows for v in row.split()[1:])


def test_a_badly_read_crop_is_not_used() -> None:
    image = np.zeros((200, 400, 3), np.uint8)

    assert pseudo.pseudo_label(FakeEngine(column(), np.full(5, 0.6)), image) is None
    low_line = np.array([0.95, 0.95, 0.3, 0.95, 0.95])
    assert pseudo.pseudo_label(FakeEngine(column(), low_line), image) is None


def test_a_crop_with_no_box_is_not_used() -> None:
    assert pseudo.pseudo_label(FakeEngine(None, None), np.zeros((50, 50, 3), np.uint8)) is None
