import numpy as np
import pytest

pytest.importorskip("torch")

from inci_lens.reading.train_trocr import TextLines, make_collate
from inci_lens.reading.trocr import LINE_HEIGHT, to_picture


def test_to_picture_has_the_line_height_and_three_channels():
    picture = to_picture(np.full((20, 100, 3), 200, np.uint8))
    assert picture.mode == "RGB" and picture.size == (320, LINE_HEIGHT)


class FakeTokenizer:
    pad_token_id = 0

    def __call__(self, texts, padding, max_length, truncation, return_tensors):
        import torch

        ids = torch.zeros(len(texts), max(len(t) for t in texts), dtype=torch.long)
        for i, text in enumerate(texts):
            ids[i, : len(text)] = 5
        return type("Encoded", (), {"input_ids": ids})()


class FakeReader:
    processor = type("Processor", (), {"tokenizer": FakeTokenizer()})()

    def pixels(self, images):
        import torch

        return torch.zeros(len(images), 3, 8, 8)


def test_text_lines_and_collate(tmp_path):
    import cv2

    for i in range(2):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.zeros((16, 40), np.uint8))
    (tmp_path / "labels.csv").write_text(
        "file,text\n0.png,Aqua  Eau\n1.png,Sel\n", encoding="utf-8"
    )
    data = TextLines(tmp_path)
    pixels, labels, images, texts = make_collate(FakeReader())([data[0], data[1]])
    assert texts == ["Aqua Eau", "Sel"] and len(images) == 2
    assert pixels.shape[0] == 2
    assert labels[1, -1] == -100  # the shorter text is padded with ignored positions
