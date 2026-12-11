import pytest

from inci_lens.data.boxes import Box, iou, parse_box, product_annotations, to_original_frame

SIZES = {"400": {"w": 400, "h": 200}, "full": {"w": 4000, "h": 2000}}


def entry(**changes) -> dict:
    return {"imgid": "2", "x1": "40", "y1": "20", "x2": "200", "y2": "100", **changes}


def test_box_is_expressed_as_fractions_of_the_photo() -> None:
    box, angle = parse_box(entry(), SIZES)

    assert (box, angle) == (Box(0.1, 0.1, 0.5, 0.5), 0)


def test_coordinates_can_refer_to_the_full_size_photo() -> None:
    box, _ = parse_box(
        entry(x1="400", y1="200", x2="2000", y2="1000", coordinates_image_size="full"), SIZES
    )

    assert box == Box(0.1, 0.1, 0.5, 0.5)


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0, Box(0.1, 0.2, 0.3, 0.4)),
        (90, Box(0.2, 0.7, 0.4, 0.9)),
        (180, Box(0.7, 0.6, 0.9, 0.8)),
        (270, Box(0.6, 0.1, 0.8, 0.3)),
    ],
)
def test_rotation_is_undone(angle, expected) -> None:
    result = to_original_frame(Box(0.1, 0.2, 0.3, 0.4), angle)

    assert result == pytest.approx(expected)


def test_a_quarter_turn_swaps_the_frame_dimensions() -> None:
    # On a photo 400 wide and 200 high, turned by 90 degrees, the frame is 200 wide and 400 high.
    box, angle = parse_box(entry(x1="0", y1="0", x2="100", y2="200", angle="90"), SIZES)

    assert angle == 90
    assert box.xmax - box.xmin == pytest.approx(0.5)
    assert box.ymax - box.ymin == pytest.approx(0.5)


@pytest.mark.parametrize(
    "bad",
    [
        {"x1": "-1", "y1": "-1"},
        {"x2": "900"},
        {"x1": "300", "x2": "100"},
        {"x1": "0", "y1": "0", "x2": "400", "y2": "200"},
        {"x1": "abc"},
        {"angle": "45"},
        {"coordinates_image_size": "1000"},
    ],
)
def test_unusable_boxes_are_rejected(bad) -> None:
    assert parse_box(entry(**bad), SIZES) is None


def test_iou() -> None:
    assert iou(Box(0, 0, 1, 1), Box(0, 0, 1, 1)) == 1
    assert iou(Box(0, 0, 0.5, 1), Box(0.5, 0, 1, 1)) == 0
    assert iou(Box(0, 0, 1, 1), Box(0, 0, 0.5, 1)) == pytest.approx(0.5)


def test_the_same_crop_selected_in_two_languages_gives_one_annotation() -> None:
    product = {
        "code": "3600542000001",
        "images": {
            "2": {"sizes": SIZES},
            "ingredients_en": entry(),
            "ingredients_fr": entry(x1="41"),
            "front_en": entry(),
        },
    }

    annotations = product_annotations(product)

    assert [(a.code, a.imgid) for a in annotations] == [("3600542000001", "2")]
    assert annotations[0].url.endswith("/360/054/200/0001/2.jpg")


def test_both_layouts_of_the_export_give_the_same_annotation() -> None:
    old = {
        "code": "3600542000001",
        "images": {"2": {"sizes": SIZES}, "ingredients_en": entry()},
    }
    new = {
        "code": "3600542000001",
        "images": {
            "uploaded": {"2": {"sizes": SIZES}},
            "selected": {"ingredients": {"en": {"imgid": "2", "generation": entry()}}},
        },
    }

    assert product_annotations(old) == product_annotations(new) != []


def test_a_photo_without_crop_gives_no_annotation_in_the_newer_layout() -> None:
    product = {
        "code": "3600542000001",
        "images": {
            "uploaded": {"2": {"sizes": SIZES}},
            "selected": {"ingredients": {"en": {"imgid": "2", "rev": "3"}}},
        },
    }

    assert product_annotations(product) == []
