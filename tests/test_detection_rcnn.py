import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from inci_lens.detection import train_rcnn  # noqa: E402
from inci_lens.detection.evaluate import load_val, read_yolo_boxes  # noqa: E402
from inci_lens.detection.rcnn import YoloFolderDataset, torch_device  # noqa: E402


@pytest.fixture
def tiny_dataset(tmp_path):
    rng = np.random.default_rng(0)
    for split, count in (("train", 4), ("val", 2)):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        for number in range(count):
            photo = rng.integers(0, 255, (120, 200, 3), dtype=np.uint8)
            cv2.imwrite(str(tmp_path / "images" / split / f"p{number}_1.jpg"), photo)
            (tmp_path / "labels" / split / f"p{number}_1.txt").write_text("0 0.5 0.5 0.4 0.2\n")
    return tmp_path


def test_learning_rate_warms_up_then_decays() -> None:
    factors = [train_rcnn.learning_rate_factor(step, 1000) for step in (0, 199, 200, 600, 999)]

    assert factors[0] < factors[1] <= 1.0
    assert factors[2] == pytest.approx(1.0)
    assert factors[2] > factors[3] > factors[4] >= 0


def test_the_dataset_gives_pixel_boxes_for_torchvision(tiny_dataset) -> None:
    image, target = YoloFolderDataset(tiny_dataset, "train")[0]

    assert image.shape == (3, 120, 200)
    assert target["boxes"].tolist() == [[60.0, 48.0, 140.0, 72.0]]
    assert target["labels"].tolist() == [1]


def test_labels_read_for_scoring_match_the_training_boxes(tiny_dataset) -> None:
    truth = read_yolo_boxes(tiny_dataset / "labels" / "val" / "p0_1.txt")

    assert truth.tolist() == [pytest.approx([0.3, 0.4, 0.7, 0.6])]
    assert [photo.name for photo, _ in load_val(tiny_dataset)] == ["p0_1.jpg", "p1_1.jpg"]


def test_a_short_training_run_writes_weights_and_scores(
    tiny_dataset, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(train_rcnn, "RUNS_DIR", tmp_path / "runs")

    train_rcnn.main(
        [
            "--data-dir", str(tiny_dataset), "--small", "--no-pretrained", "--epochs", "1",
            "--batch", "2", "--device", "cpu", "--workers", "0", "--name", "t",
        ]
    )  # fmt: skip

    run = tmp_path / "runs" / "t"
    assert (run / "weights" / "best.pt").exists()
    config = json.loads((run / "run_config.json").read_text())
    assert 0.0 <= config["val_scores"]["map50"] <= 1.0


def test_the_ultralytics_gpu_name_is_translated_for_pytorch() -> None:
    assert torch_device("0") == "cuda"
    assert torch_device("cpu") == "cpu"
    assert torch_device("mps") == "mps"
    assert torch_device("cuda:1") == "cuda:1"
    torch.empty(1, device=torch_device("cpu"))  # a name PyTorch accepts
