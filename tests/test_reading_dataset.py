import cv2
import numpy as np
import pytest

from inci_lens.reading.lines import ALPHABET, HEIGHT, MAX_WIDTH, decode, encode, preprocess


def test_alphabet_has_no_duplicate():
    assert len(set(ALPHABET)) == len(ALPHABET)


def test_encode_then_decode_through_ctc():
    indices = encode("Aqua, CI 77492")
    assert 0 not in indices  # index 0 is the blank
    # A reader must put a blank between two identical letters ("77"), or they are merged.
    spaced = [i for index in indices for i in (index, 0)]
    assert decode(spaced) == "Aqua, CI 77492"
    assert decode(indices) == "Aqua, CI 7492"


def test_encode_cleans_spaces_and_drops_unknown_characters():
    assert decode(encode("  Aqua \n  中 Water ")) == "Aqua Water"


def test_ctc_decode_merges_repeats_and_removes_blanks():
    a, b = encode("a")[0], encode("b")[0]
    assert decode([a, a, 0, a, b, b, 0]) == "aab"  # a blank separates a genuine double letter
    assert decode([0, 0]) == ""


def test_preprocess_fixes_the_height_and_scales_values():
    wide = np.full((64, 640, 3), 255, np.uint8)
    out = preprocess(wide)
    assert out.shape == (HEIGHT, 320)
    assert out.dtype == np.float32 and out.min() == 1.0
    assert preprocess(np.zeros((10, 20), np.uint8)).max() == -1.0


def test_preprocess_limits_the_width():
    assert preprocess(np.zeros((10, 100000), np.uint8)).shape == (HEIGHT, MAX_WIDTH)
    assert preprocess(np.zeros((100, 1), np.uint8)).shape[1] == 8


def test_dataset_and_collate(tmp_path):
    torch = pytest.importorskip("torch")
    from inci_lens.reading.dataset import LinesDataset, collate

    rows = [("a.png", "Aqua", 100), ("b.png", "Sodium Chloride", 300), ("c.png", "###中", 50)]
    for name, _, width in rows:
        cv2.imwrite(str(tmp_path / name), np.full((32, width, 3), 200, np.uint8))
    (tmp_path / "labels.csv").write_text(
        "file,text\n" + "".join(f"{n},{t}\n" for n, t, _ in rows), encoding="utf-8"
    )
    data = LinesDataset(tmp_path)
    assert len(data) == 3  # "###" is in the alphabet, so it is kept
    images, widths, targets, lengths = collate([data[0], data[1]])
    assert images.shape == (2, 1, HEIGHT, 300)
    assert widths.tolist() == [100, 300]
    assert lengths.tolist() == [4, 15] and targets.shape == (19,)
    assert torch.all(images[0, :, :, 100:] == 1.0)  # padding is white
