"""A small CRNN: convolutions look at the picture, a recurrent layer reads it left to right.

The picture of a line (height 32) is shrunk 4 times in width, so each column of the result
describes about 4 pixels of the line. For each column the model outputs a score for every
character of the alphabet and for the blank; the CTC loss then lines the columns up with the text.
"""

import torch
from torch import nn

from inci_lens.reading.lines import ALPHABET, BLANK, decode

WIDTH_REDUCTION = 4


def block(inputs: int, outputs: int) -> list[nn.Module]:
    return [
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    ]


class CRNN(nn.Module):
    def __init__(self, hidden: int = 256, channels: int = 64):
        super().__init__()
        c = channels
        self.features = nn.Sequential(
            *block(1, c),
            nn.MaxPool2d(2, 2),  # 16 x W/2
            *block(c, 2 * c),
            nn.MaxPool2d(2, 2),  # 8 x W/4
            *block(2 * c, 4 * c),
            *block(4 * c, 4 * c),
            nn.MaxPool2d((2, 1)),  # 4 x W/4: keep the width, it is the reading direction
            *block(4 * c, 4 * c),
            nn.MaxPool2d((2, 1)),  # 2 x W/4
        )
        self.reduce = nn.Linear(4 * c * 2, hidden)
        self.recurrent = nn.LSTM(hidden, hidden, num_layers=2, bidirectional=True, dropout=0.2)
        self.classify = nn.Linear(2 * hidden, len(ALPHABET) + 1)  # +1 for the blank

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """(batch, 1, 32, width) to log-probabilities (columns, batch, characters)."""
        maps = self.features(images)  # (batch, channels, 2, columns)
        batch, channels, height, columns = maps.shape
        sequence = maps.permute(3, 0, 1, 2).reshape(columns, batch, channels * height)
        sequence, _ = self.recurrent(torch.relu(self.reduce(sequence)))
        return self.classify(sequence).log_softmax(dim=2)


def output_lengths(widths: torch.Tensor) -> torch.Tensor:
    """Number of columns the model gives for lines of these widths in pixels."""
    return torch.clamp(widths // WIDTH_REDUCTION, min=1)


@torch.no_grad()
def read(model: nn.Module, images: torch.Tensor, widths: torch.Tensor) -> list[str]:
    """Text of each line of a batch (greedy CTC reading)."""
    model.eval()
    log_probs = model(images)
    best = log_probs.argmax(dim=2).T  # (batch, columns)
    lengths = output_lengths(widths)
    return [decode(row[:n].tolist()) for row, n in zip(best, lengths, strict=True)]


def ctc_loss(log_probs, targets, widths, lengths) -> torch.Tensor:
    loss = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    return loss(log_probs, targets, output_lengths(widths), lengths)
