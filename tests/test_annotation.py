import json
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from inci_lens.annotation.prepare import photo_source, rotate_upright
from inci_lens.annotation.server import App, make_server
from inci_lens.annotation.store import AnnotationStore, clean_annotation

CODES = {"111", "222"}
BOX = {"xmin": 0.1, "ymin": 0.2, "xmax": 0.6, "ymax": 0.5}


def done(**changes) -> dict:
    return {"code": "111", "status": "done", "box": BOX, "text": "Aqua,  Glycerin\n", **changes}


def test_a_done_annotation_is_cleaned() -> None:
    result = clean_annotation(done(), CODES)

    assert result["text"] == "Aqua, Glycerin"
    assert result["box"] == BOX


def test_not_a_photo_keeps_no_box_and_no_text() -> None:
    result = clean_annotation({"code": "222", "status": "not_a_photo", "text": "ignored"}, CODES)

    assert result == {"code": "222", "status": "not_a_photo", "box": None, "text": ""}


@pytest.mark.parametrize(
    "bad",
    [
        {"code": "999"},
        {"status": "maybe"},
        {"box": None},
        {"box": {**BOX, "xmax": 1.2}},
        {"box": {**BOX, "xmax": 0.1}},
        {"box": {**BOX, "xmin": "left"}},
        {"box": {"xmin": 0, "ymin": 0}},
        {"text": "   "},
        {"text": None},
        {"text": "a" * 6000},
    ],
)
def test_bad_annotations_are_refused(bad) -> None:
    with pytest.raises(ValueError):
        clean_annotation(done(**bad), CODES)


def test_not_an_object_is_refused() -> None:
    with pytest.raises(ValueError, match="object"):
        clean_annotation(["done"], CODES)


def test_the_store_keeps_every_annotation_and_replaces_by_barcode(tmp_path) -> None:
    store = AnnotationStore(tmp_path / "nested" / "annotations.json")
    assert store.load() == {}

    store.save(clean_annotation(done(), CODES))
    store.save(clean_annotation({"code": "222", "status": "not_a_photo"}, CODES))
    saved = store.save(clean_annotation(done(text="Aqua"), CODES))

    assert set(saved) == CODES
    assert saved["111"]["text"] == "Aqua"
    assert not (tmp_path / "nested" / "annotations.tmp").exists()


def test_rotation_turns_the_photo_clockwise() -> None:
    image = np.zeros((2, 4, 3), np.uint8)
    image[0, 0] = 255  # top left

    rotated = rotate_upright(image, 90)

    assert rotated.shape[:2] == (4, 2)
    assert rotated[0, 1].tolist() == [255, 255, 255]  # top left goes to top right
    assert rotate_upright(image, 0) is image
    assert rotate_upright(image, 45) is image


def test_photo_source_reads_the_photo_id_and_rotation() -> None:
    product = {"images": {"ingredients_en": {"imgid": 3, "angle": "270"}}}

    assert photo_source(product, "en") == ("3", 270)
    assert photo_source({"images": {"ingredients_en": {"imgid": "2", "angle": None}}}, "en") == (
        "2",
        0,
    )
    newer = {
        "images": {"selected": {"ingredients": {"fr": {"imgid": "4", "generation": {"angle": 90}}}}}
    }
    assert photo_source(newer, "fr") == ("4", 90)
    with pytest.raises(ValueError, match="source"):
        photo_source({"images": {}}, "en")


@pytest.fixture
def running_app(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    cv2.imwrite(str(photos / "111.jpg"), np.full((20, 30, 3), 200, np.uint8))
    app = App(
        items=[{"code": "111", "text": "Aqua"}, {"code": "222", "text": "Parfum"}],
        store=AnnotationStore(tmp_path / "annotations.json"),
        photo_dir=photos,
        page="<html>page</html>",
    )
    server = make_server(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", app
    server.shutdown()
    server.server_close()


def call(url: str, payload: object = None, host: str | None = None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    if host:
        request.add_header("Host", host)
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_the_page_items_and_photos_are_served(running_app) -> None:
    url, _ = running_app

    assert call(url + "/") == (200, b"<html>page</html>")
    status, body = call(url + "/api/items")
    assert status == 200
    assert [item["code"] for item in json.loads(body)["items"]] == ["111", "222"]
    status, body = call(url + "/photo/111.jpg")
    assert status == 200 and body[:2] == b"\xff\xd8"


@pytest.mark.parametrize("path", ["/photo/222.jpg", "/photo/../../etc/passwd.jpg", "/other"])
def test_other_files_are_not_served(running_app, path) -> None:
    url, _ = running_app

    assert call(url + path)[0] == 404


def test_an_annotation_is_validated_then_saved(running_app) -> None:
    url, app = running_app

    status, body = call(url + "/api/annotation", done())
    assert status == 200
    assert json.loads(body)["annotations"]["111"]["text"] == "Aqua, Glycerin"
    assert app.store.load()["111"]["status"] == "done"

    status, body = call(url + "/api/annotation", done(box=None))
    assert status == 400
    assert "box" in json.loads(body)["error"]


def test_invalid_json_is_refused(running_app) -> None:
    url, _ = running_app
    request = urllib.request.Request(url + "/api/annotation", data=b"{not json", method="POST")

    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request)

    assert error.value.code == 400


def test_requests_for_a_foreign_host_name_are_refused(running_app) -> None:
    url, _ = running_app

    assert call(url + "/api/items", host="evil.example.com")[0] == 403
    assert call(url + "/api/annotation", done(), host="evil.example.com")[0] == 403


def test_the_frozen_test_set_fills_up_with_reserves_in_draw_order() -> None:
    from inci_lens.annotation.freeze import choose

    items = [
        {"code": "a", "split": "test_annotated", "rank": 1},
        {"code": "b", "split": "test_annotated", "rank": 2},
        {"code": "c", "split": "reserve", "rank": 9},
        {"code": "d", "split": "reserve", "rank": 8},
        {"code": "e", "split": "reserve", "rank": 10},
    ]
    annotations = {code: {"status": "done"} for code in "acde"}
    annotations["b"] = {"status": "not_a_photo"}

    rows = choose(items, annotations, target=3)

    assert [(r["code"], r["role"]) for r in rows] == [
        ("a", "test"),
        ("d", "test"),
        ("c", "test"),
        ("e", "extra"),
    ]


def test_too_few_annotated_photos_is_an_error() -> None:
    from inci_lens.annotation.freeze import choose

    with pytest.raises(ValueError, match="needed"):
        choose([{"code": "a", "split": "reserve", "rank": 1}], {"a": {"status": "done"}}, target=2)
