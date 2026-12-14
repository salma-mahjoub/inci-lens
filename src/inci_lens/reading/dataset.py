"""Training data for the line readers: pictures of lines with their text (`labels.csv`)."""

import csv
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset

from inci_lens.reading.lines import encode, preprocess


class LinesDataset(Dataset):
    """Lines made by `inci_lens.synthetic.generate`: one folder with the pictures and labels.csv."""

    def __init__(self, folder: Path, limit: int | None = None):
        self.folder = Path(folder)
        with (self.folder / "labels.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        rows = [row for row in rows if encode(row["text"])]  # nothing to learn from an empty text
        self.rows = rows[:limit]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        image = cv2.imread(str(self.folder / row["file"]))
        if image is None:
            raise FileNotFoundError(self.folder / row["file"])
        picture = torch.from_numpy(preprocess(image)).unsqueeze(0)  # (1, height, width)
        return picture, torch.tensor(encode(row["text"]), dtype=torch.long)


def collate(batch: list[tuple[torch.Tensor, torch.Tensor]]):
    """Group lines of different widths: pad them on the right with white (the paper colour).

    Returns the images (batch, 1, height, widest), their real widths, the texts of the batch put
    one after the other, and the length of each text: the format the CTC loss expects.
    """
    pictures, texts = zip(*batch, strict=True)
    widths = torch.tensor([picture.shape[-1] for picture in pictures])
    images = torch.ones(len(batch), 1, pictures[0].shape[1], int(widths.max()))
    for i, picture in enumerate(pictures):
        images[i, :, :, : picture.shape[-1]] = picture
    lengths = torch.tensor([len(text) for text in texts])
    return images, widths, torch.cat(texts), lengths
