"""TrOCR: a transformer that reads a picture of a text line (Microsoft, MIT licence).

The picture goes through an image encoder (patches of the line), and a text decoder writes the
characters one after the other. We start from `microsoft/trocr-small-printed`, already good on
printed text, and fine-tune it on our synthetic lines.

The line is resized by the processor to a 384 x 384 square, whatever its shape. Lines are kept at
height 64 (`pack --height 64`) so that the letters have enough pixels before that resizing.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

MODEL_NAME = "microsoft/trocr-small-printed"
LINE_HEIGHT = 64
MAX_TOKENS = 128  # the longest synthetic lines are about 100 characters, 40 to 60 tokens


def to_picture(line: np.ndarray) -> Image.Image:
    """A line (grey or colour, any size) as an RGB picture of height LINE_HEIGHT."""
    from inci_lens.reading.lines import resize_line

    return Image.fromarray(resize_line(line, LINE_HEIGHT)).convert("RGB")


class TrocrReader:
    """A fine-tuned TrOCR with the same job as the CRNN: lines in, texts out."""

    def __init__(self, processor, model, device: str = "cpu"):
        self.processor, self.device = processor, device
        self.model = model.to(device).eval()

    @classmethod
    def load(cls, source: str | Path = MODEL_NAME, device: str = "cpu") -> "TrocrReader":
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        processor = TrOCRProcessor.from_pretrained(str(source))
        model = VisionEncoderDecoderModel.from_pretrained(str(source))
        tokenizer = processor.tokenizer
        model.config.decoder_start_token_id = tokenizer.cls_token_id
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.eos_token_id = tokenizer.sep_token_id
        return cls(processor, model, device)

    def pixels(self, lines: list[np.ndarray]) -> torch.Tensor:
        pictures = [to_picture(line) for line in lines]
        return self.processor(images=pictures, return_tensors="pt").pixel_values

    @torch.no_grad()
    def read(self, lines: list[np.ndarray], beams: int = 1) -> list[str]:
        """Text of each line (greedy reading by default)."""
        self.model.eval()
        ids = self.model.generate(
            self.pixels(lines).to(self.device), max_length=MAX_TOKENS, num_beams=beams
        )
        return self.processor.batch_decode(ids, skip_special_tokens=True)

    def save(self, folder: Path) -> None:
        self.model.save_pretrained(folder)
        self.processor.save_pretrained(folder)


def read_grey(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image
