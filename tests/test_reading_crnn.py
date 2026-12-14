import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from inci_lens.reading.crnn import CRNN, ctc_loss, output_lengths, read  # noqa: E402
from inci_lens.reading.dataset import LinesDataset, collate  # noqa: E402
from inci_lens.reading.lines import ALPHABET  # noqa: E402
from inci_lens.reading.train_crnn import split_indices, validate, without_seen_texts  # noqa: E402


def test_output_shape_and_lengths():
    model = CRNN(hidden=32, channels=8)
    images = torch.zeros(3, 1, 32, 100)
    out = model(images)
    assert out.shape == (25, 3, len(ALPHABET) + 1)
    assert torch.allclose(out.exp().sum(dim=2), torch.ones(25, 3), atol=1e-4)
    assert output_lengths(torch.tensor([100, 3])).tolist() == [25, 1]


def test_split_indices_keep_the_end_aside():
    train, val = split_indices(100)
    assert train == list(range(95)) and val == list(range(95, 100))
    assert split_indices(1) == ([0], [])


def test_model_learns_a_few_lines(tmp_path):
    """The loss must go down and the model must read back lines it has seen many times."""
    texts = ["Aqua", "Parfum", "Sodium Chloride", "CI 77492", "Glycerin", "Citric Acid"]
    for i, text in enumerate(texts):
        image = np.full((40, 40 + 18 * len(text), 3), 255, np.uint8)
        cv2.putText(image, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.imwrite(str(tmp_path / f"{i}.png"), image)
    rows = "".join(f"{i}.png,{t}\n" for i, t in enumerate(texts))
    (tmp_path / "labels.csv").write_text("file,text\n" + rows, encoding="utf-8")

    torch.manual_seed(0)
    data = LinesDataset(tmp_path)
    batch = collate([data[i] for i in range(len(data))])
    images, widths, targets, lengths = batch
    model = CRNN(hidden=64, channels=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(500):
        model.train()
        loss = ctc_loss(model(images), targets, widths, lengths)
        first = first or loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < first / 5
    assert validate(model, [batch], "cpu")["cer"] < 0.4
    assert read(model, images, widths)[0] != ""


def test_texts_of_validation_are_removed_from_training():
    rows = [{"text": t} for t in ["a", "b", "a", "c"]]
    assert without_seen_texts(rows, [0, 1, 2], [3, 0]) == [1]
