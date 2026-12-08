import pytest

from inci_lens.data.images import BASE_URL, build_candidate, download_image, image_url


@pytest.mark.parametrize(
    ("code", "folders"),
    [("3600542000001", "360/054/200/0001"), ("00032831", "000/000/003/2831")],
)
def test_image_url_splits_the_padded_barcode(code, folders) -> None:
    assert image_url(code, "fr", 7) == f"{BASE_URL}/{folders}/ingredients_fr.7.full.jpg"


def test_image_url_rejects_a_non_numeric_barcode() -> None:
    with pytest.raises(ValueError, match="barcode"):
        image_url("../../etc", "fr", 1)


def test_build_candidate_picks_the_most_official_text() -> None:
    size = {"full": {"w": 800, "h": 600}}
    product = {
        "code": "3600542000001",
        "images": [
            {"key": "ingredients_es", "rev": 3, "sizes": size},
            {"key": "ingredients_en", "rev": 5, "sizes": size},
        ],
        "ingredients_text": [
            {"lang": "es", "text": "Agua, Glicerina"},
            {"lang": "en", "text": "Aqua, _Glycerin_"},
        ],
    }

    candidate = build_candidate(product, frozenset({"aqua", "glycerin"}))

    assert (candidate.lang, candidate.text) == ("en", "Aqua, Glycerin")
    assert candidate.url.endswith("ingredients_en.5.full.jpg")


def test_download_image_never_fetches_twice(tmp_path) -> None:
    calls = []
    target = tmp_path / "photo.jpg"

    def get(url: str) -> bytes:
        calls.append(url)
        return b"jpeg"

    assert download_image("u", target, get) is True
    assert download_image("u", target, get) is False
    assert (target.read_bytes(), calls) == (b"jpeg", ["u"])
