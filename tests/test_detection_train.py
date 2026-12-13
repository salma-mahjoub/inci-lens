import zipfile

import cv2
import numpy as np

from inci_lens.detection.config import write_dataset_yaml
from inci_lens.detection.pack import pack, shrink
from inci_lens.detection.train import AUGMENTATION, parse_args, pick_device


def test_the_best_available_device_is_chosen() -> None:
    assert pick_device(cuda=True, mps=True) == "0"
    assert pick_device(cuda=False, mps=True) == "mps"
    assert pick_device(cuda=False, mps=False) == "cpu"


def test_text_is_never_mirrored_during_training() -> None:
    assert AUGMENTATION["fliplr"] == 0.0 and AUGMENTATION["flipud"] == 0.0


def test_defaults_are_reproducible() -> None:
    args = parse_args([])

    assert args.seed == 0 and args.imgsz == 640 and args.fraction == 1.0


def test_dataset_yaml_points_to_the_folder(tmp_path) -> None:
    text = write_dataset_yaml(tmp_path).read_text()

    assert f"path: {tmp_path.resolve()}" in text
    assert "0: ingredients" in text


def test_shrink_keeps_the_aspect_ratio_and_never_enlarges() -> None:
    big = np.zeros((1000, 2000, 3), np.uint8)

    assert shrink(big, 1000).shape[:2] == (500, 1000)
    assert shrink(big, 4000) is big


def test_pack_holds_each_photo_with_its_label(tmp_path) -> None:
    folder = tmp_path / "yolo"
    (folder / "images" / "train").mkdir(parents=True)
    (folder / "labels" / "train").mkdir(parents=True)
    cv2.imwrite(str(folder / "images" / "train" / "a_1.jpg"), np.zeros((40, 80, 3), np.uint8))
    (folder / "labels" / "train" / "a_1.txt").write_text("0 0.5 0.5 0.2 0.2\n")

    count = pack(folder, tmp_path / "out.zip", max_side=40)

    assert count == 1
    with zipfile.ZipFile(tmp_path / "out.zip") as zipped:
        assert sorted(zipped.namelist()) == [
            "yolo/images/train/a_1.jpg",
            "yolo/labels/train/a_1.txt",
        ]
