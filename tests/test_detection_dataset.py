import cv2
import numpy as np
import pytest

from inci_lens.data.boxes import Annotation
from inci_lens.detection.dataset import build, split_of, yolo_line


def annotation(code: str, imgid: str = "1", box=(0.1, 0.2, 0.5, 0.6)) -> Annotation:
    xmin, ymin, xmax, ymax = box
    return Annotation(code, imgid, 0, xmin, ymin, xmax, ymax, "url", f"{code}_{imgid}.jpg")


def test_yolo_line_gives_centre_and_size() -> None:
    assert yolo_line(annotation("1")) == "0 0.300000 0.400000 0.400000 0.400000"


def test_the_split_is_stable_and_about_the_right_share() -> None:
    codes = [str(number) for number in range(2000)]

    assert [split_of(c) for c in codes] == [split_of(c) for c in codes]
    share = sum(split_of(c) == "val" for c in codes) / len(codes)
    assert 0.12 < share < 0.18


@pytest.fixture
def photos(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    for name in ("11_1.jpg", "11_2.jpg", "22_1.jpg"):
        cv2.imwrite(str(folder / name), np.zeros((10, 20, 3), np.uint8))
    return folder


def test_all_photos_of_a_product_go_to_the_same_set(photos, tmp_path) -> None:
    boxes = [annotation("11", "1"), annotation("11", "2"), annotation("22")]

    counts = build(boxes, photos, tmp_path / "yolo")

    assert counts["train"] + counts["val"] == 3
    where = {s for s in ("train", "val") if list((tmp_path / "yolo" / "images" / s).glob("11_*"))}
    assert len(where) == 1


def test_several_boxes_of_a_photo_share_one_label_file(photos, tmp_path) -> None:
    boxes = [annotation("11", box=(0, 0, 0.5, 0.5)), annotation("11", box=(0.5, 0.5, 1, 1))]

    build(boxes, photos, tmp_path / "yolo")

    label = next((tmp_path / "yolo" / "labels").glob("*/11_1.txt"))
    assert len(label.read_text().splitlines()) == 2
    assert "names:\n  0: ingredients" in (tmp_path / "yolo" / "dataset.yaml").read_text()


def test_missing_photos_are_counted_not_fatal(photos, tmp_path) -> None:
    counts = build([annotation("33")], photos, tmp_path / "yolo")

    assert counts["missing"] == 1
    assert counts["train"] + counts["val"] == 0


def test_a_product_of_the_evaluation_sets_is_refused(photos, tmp_path) -> None:
    with pytest.raises(ValueError, match="evaluation"):
        build([annotation("11")], photos, tmp_path / "yolo", excluded=frozenset({"11"}))
