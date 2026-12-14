import zipfile

import cv2
import numpy as np

from inci_lens.reading.pack import pack


def test_pack_keeps_each_level_with_its_labels(tmp_path):
    for level in ("simple", "realistic"):
        folder = tmp_path / "lines" / level
        folder.mkdir(parents=True)
        for i in range(3):
            cv2.imwrite(str(folder / f"{i:06d}.png"), np.zeros((8, 20, 3), np.uint8))
        (folder / "labels.csv").write_text("file,text\n", encoding="utf-8")
    (tmp_path / "lines" / "preview.png").write_bytes(b"not a level")

    counts = pack(tmp_path / "lines", tmp_path / "out.zip")
    assert counts == {"realistic": 3, "simple": 3}
    names = set(zipfile.ZipFile(tmp_path / "out.zip").namelist())
    with zipfile.ZipFile(tmp_path / "out.zip") as zipped:
        small = cv2.imdecode(
            np.frombuffer(zipped.read("lines/simple/000000.png"), np.uint8), cv2.IMREAD_UNCHANGED
        )
    assert small.shape == (32, 80)  # grey, 32 high, proportions kept (8 x 20 -> 32 x 80)
    assert "lines/simple/labels.csv" in names and "lines/realistic/000002.png" in names
    assert not any("preview" in name for name in names)


def test_pack_without_levels_is_empty(tmp_path):
    (tmp_path / "lines").mkdir()
    assert pack(tmp_path / "lines", tmp_path / "out.zip") == {}
