import json

import cv2
import numpy as np
import pandas as pd

from inci_lens.reading import failures


def stripes(width: int = 400, height: int = 200) -> np.ndarray:
    image = np.full((height, width), 255, np.uint8)
    image[:, ::4] = 0
    return image


def test_blurring_lowers_the_sharpness() -> None:
    sharp = failures.sharpness(stripes())
    blurred = failures.sharpness(cv2.GaussianBlur(stripes(), (0, 0), 3))

    assert blurred < sharp / 5


def test_sharpness_does_not_depend_on_the_size_of_the_crop() -> None:
    small = failures.sharpness(cv2.resize(stripes(), (800, 400), interpolation=cv2.INTER_NEAREST))
    large = failures.sharpness(cv2.resize(stripes(), (1600, 800), interpolation=cv2.INTER_NEAREST))

    assert abs(small - large) / small < 0.2


def test_contrast_and_glare() -> None:
    flat = np.full((50, 50), 128, np.uint8)
    white = np.full((50, 50), 255, np.uint8)

    assert failures.contrast(flat) == 0
    assert failures.contrast(stripes()) == 255
    assert failures.glare(white) == 1.0 and failures.glare(flat) == 0.0


def test_line_geometry_gives_count_height_and_tilt() -> None:
    flat = np.array([[0, 0], [200, 0], [200, 20], [0, 20]], float)
    tilted = np.array([[0, 5], [200, 5], [200, 25], [0, 25]], float)
    angle = np.radians(10)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    result = failures.line_geometry(np.stack([flat, tilted, flat @ turn.T]))

    assert result["lines"] == 3
    assert abs(result["text_height"] - 20) < 1e-6
    assert abs(result["tilt"] - 0) < 1e-6  # the median of 0, 0 and 10 degrees


def test_no_line_gives_nan_measures() -> None:
    result = failures.line_geometry(np.zeros((0, 4, 2)))

    assert result["lines"] == 0 and np.isnan(result["text_height"])


def test_measure_marks_a_tall_crop_and_a_dark_one() -> None:
    dark_tall = np.full((300, 100, 3), 20, np.uint8)

    result = failures.measure(dark_tall, np.zeros((0, 4, 2)))

    assert result["aspect"] == 3.0 and result["dark"] == 1.0


def test_reader_errors_join_test_and_dev_results(tmp_path) -> None:
    def write(name: str, code: str, edits: int) -> None:
        item = {"code": code, "char_edits": edits, "chars": 10}
        (tmp_path / name).write_text(json.dumps({"items": [item]}))

    for names, edits in (
        (("crnn-hard_test_permissive.json", "crnn-hard_dev_permissive.json"), (2, 5)),
        (("rapidocr_test.json", "rapidocr_dev.json"), (3, 10)),
    ):
        write(names[0], "a", edits[0])
        write(names[1], "b", edits[1])

    table = failures.reader_errors(tmp_path)

    assert table.loc["a", "cer_crnn"] == 0.2 and table.loc["b", "cer_rapidocr"] == 1.0


def test_correlation_sign_tells_which_way_the_error_goes() -> None:
    table = pd.DataFrame({m: np.arange(10.0) for m in failures.MEASURES})
    table["sharpness"] = -np.arange(10.0)
    table["cer"] = np.arange(10.0)

    found = failures.correlations(table, "cer")

    assert found["aspect"] > 0.99 and found["sharpness"] < -0.99
