import json
import random
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from inci_lens.annotation import lines_prepare, lines_server
from inci_lens.annotation.store import AnnotationStore

CODES = {"123_1-0"}


def test_small_square_or_unreadable_pieces_are_not_lines() -> None:
    assert lines_prepare.usable(np.zeros((20, 200, 3)), 0.9)
    assert not lines_prepare.usable(np.zeros((10, 200, 3)), 0.9)
    assert not lines_prepare.usable(np.zeros((20, 40, 3)), 0.9)
    assert not lines_prepare.usable(np.zeros((20, 200, 3)), 0.1)


def test_a_few_lines_are_picked_and_stay_in_order() -> None:
    lines = [np.full((1, 1), i) for i in range(20)]

    picked = [int(line[0, 0]) for line in lines_prepare.pick(lines, 6, random.Random(0))]

    assert len(picked) == 6 and picked == sorted(picked)
    assert len(lines_prepare.pick(lines[:2], 6, random.Random(0))) == 2


def test_a_transcription_is_cleaned_and_a_skip_keeps_no_text() -> None:
    done = lines_server.clean_line(
        {"code": "123_1-0", "status": "done", "text": "  AQUA,   GLYCERIN "}, CODES
    )
    skip = lines_server.clean_line({"code": "123_1-0", "status": "skip", "text": "x"}, CODES)

    assert done["text"] == "AQUA, GLYCERIN" and skip["text"] == ""


@pytest.mark.parametrize(
    "payload",
    [
        {"code": "other", "status": "done", "text": "AQUA"},
        {"code": "123_1-0", "status": "done", "text": "  "},
        {"code": "123_1-0", "status": "maybe", "text": "AQUA"},
        "AQUA",
    ],
)
def test_bad_answers_are_refused(payload) -> None:
    with pytest.raises(ValueError):
        lines_server.clean_line(payload, CODES)


@pytest.fixture
def server(tmp_path):
    (tmp_path / "123_1-0.png").write_bytes(b"png")
    app = lines_server.App(
        items=[{"code": "123_1-0", "product": "123", "text": "AQVA"}],
        store=AnnotationStore(tmp_path / "answers.json"),
        crop_dir=tmp_path,
        page="<html></html>",
    )
    running = lines_server.make_server(app, port=0)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_port}", tmp_path / "answers.json"
    running.shutdown()


def post(url: str, payload: dict, content_type: str = "application/json"):
    request = urllib.request.Request(
        url + "/api/line", json.dumps(payload).encode(), {"Content-Type": content_type}
    )
    return urllib.request.urlopen(request)


def test_the_page_serves_the_line_and_saves_the_answer(server) -> None:
    url, saved = server

    assert urllib.request.urlopen(url + "/line/123_1-0.png").read() == b"png"
    post(url, {"code": "123_1-0", "status": "done", "text": "AQUA"})

    assert json.loads(saved.read_text())["123_1-0"]["text"] == "AQUA"


def test_other_files_and_other_sites_are_refused(server) -> None:
    url, saved = server

    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(url + "/line/../answers.png")
    with pytest.raises(urllib.error.HTTPError):
        post(url, {"code": "123_1-0", "status": "skip"}, content_type="text/plain")
    assert not saved.exists()


def test_a_product_stays_on_one_side_and_skips_are_not_exported() -> None:
    from inci_lens.annotation import lines_export

    items = [{"code": f"{p}_1-{n}", "product": p, "text": ""} for p in ("a", "b") for n in range(3)]
    answers = {i["code"]: {"code": i["code"], "status": "done", "text": "AQUA"} for i in items}
    answers["a_1-0"]["status"] = "skip"

    chosen = lines_export.rows(items, answers)

    assert len(chosen) == 5
    for product in ("a", "b"):
        assert len({r["split"] for r in chosen if r["product"] == product}) == 1
    assert lines_export.split_of("a") == lines_export.split_of("a")
