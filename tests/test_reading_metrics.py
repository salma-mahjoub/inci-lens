import numpy as np

from inci_lens.reading.baseline import crop, reading_order
from inci_lens.reading.metrics import edit_distance, error_counts, normalize, rates


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance(["a", "b"], ["a", "c"]) == 1


def test_normalize_ignores_case_and_spacing():
    assert normalize("  Aqua /  WATER\n") == "aqua / water"


def test_error_counts_and_rates():
    first = error_counts("Aqua, Parfum", "aqua parfum")
    assert first["char_edits"] == 1 and first["chars"] == 12
    assert first["word_edits"] == 1 and first["words"] == 2
    perfect = error_counts("sodium chloride", "Sodium  Chloride")
    assert perfect["char_edits"] == 0
    both = rates([first, perfect])
    assert both["cer"] == 1 / (12 + 15)
    assert both["wer"] == 1 / 4


def test_crop_uses_fractions():
    photo = np.zeros((100, 200, 3), np.uint8)
    cut = crop(photo, {"xmin": 0.25, "ymin": 0.1, "xmax": 0.75, "ymax": 0.5})
    assert cut.shape[:2] == (40, 100)


def test_reading_order_top_to_bottom_then_left_to_right():
    def box(x, y):
        return [[x, y], [x + 10, y], [x + 10, y + 5], [x, y + 5]]

    boxes = np.array([box(50, 0), box(0, 20), box(0, 0)], float)
    assert reading_order(boxes, ["b", "c", "a"]) == "a b c"
    assert reading_order(np.empty((0, 4, 2)), []) == ""


def test_split_codes_use_the_frozen_roles(tmp_path):
    from inci_lens.reading.baseline import split_codes

    frozen = tmp_path / "frozen.csv"
    frozen.write_text("code,role,origin,rank\n1,test,a,1\n2,extra,b,2\n3,test,a,3\n")
    assert split_codes("test", frozen) == ["1", "3"]
    assert split_codes("dev", frozen) == ["2"]


def test_upscale_multiplies_both_sides():
    from inci_lens.reading.baseline import upscale

    image = np.zeros((10, 20, 3), np.uint8)
    assert upscale(image, 1) is image
    assert upscale(image, 2).shape[:2] == (20, 40)


def _striped(angle: float) -> np.ndarray:
    """White page with thick black horizontal lines, turned by `angle` degrees."""
    import cv2

    page = np.full((200, 300, 3), 255, np.uint8)
    for y in range(30, 180, 25):
        page[y : y + 6, 20:280] = 0
    height, width = page.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(page, matrix, (width, height), borderValue=(255, 255, 255))


def test_skew_angle_finds_the_tilt():
    from inci_lens.reading.baseline import skew_angle

    assert abs(skew_angle(_striped(0))) <= 1
    # A page turned by +10 degrees must be turned back by about -10.
    assert abs(skew_angle(_striped(10)) + 10) <= 1.5
    assert abs(skew_angle(_striped(-7)) - 7) <= 1.5


def test_deskew_keeps_the_content():
    from inci_lens.reading.baseline import deskew, rotate

    image = _striped(0)
    assert deskew(image).shape[0] >= image.shape[0] - 2
    assert rotate(image, 90).shape[:2] == (300, 200)
