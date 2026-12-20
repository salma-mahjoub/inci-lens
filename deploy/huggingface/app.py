"""Test page for the inci-lens reader: a photo of an ingredient list in, the text read out.

Run on Hugging Face Spaces (see deploy/huggingface/README.md) or here:

    MODEL_ID=models/trocr-base/best uv run --extra ocr --extra trocr --with gradio \
        python deploy/huggingface/app.py

The photo must already be cropped around the ingredient list (the list finder is not part of this
demo). A private model needs the Space secret HF_TOKEN.
"""

import os

import cv2
import gradio as gr
from rapidocr import RapidOCR

from inci_lens.reading.label import draw_lines, read_label
from inci_lens.reading.pipeline import PERMISSIVE
from inci_lens.reading.trocr import TrocrReader

MODEL_ID = os.environ.get("MODEL_ID", "models/trocr-base/best")

reader = TrocrReader.load(MODEL_ID)
finder = RapidOCR(params=PERMISSIVE)
orienter = RapidOCR()


def run(photo, turn_upright: bool, beams: int):
    """Photo as an RGB array in; the text, the outlined lines and the line list out."""
    if photo is None:
        raise gr.Error("Add a photo of an ingredient list first.")
    image = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)
    reading = read_label(
        image, reader, finder, orienter if turn_upright else None, beams=int(beams), cap=True
    )
    if not reading.lines:
        raise gr.Error("No text line was found. Crop closer to the ingredient list.")
    lines = "\n".join(f"{i}. {text}" for i, (_, text) in enumerate(reading.lines, start=1))
    return reading.text, draw_lines(reading), lines


demo = gr.Interface(
    fn=run,
    inputs=[
        gr.Image(type="numpy", label="Ingredient list (cropped photo)"),
        gr.Checkbox(value=True, label="Turn tall crops upright"),
        gr.Slider(1, 4, value=4, step=1, label="Beam search (1 = fast, 4 = more careful)"),
    ],
    outputs=[
        gr.Textbox(label="Text read", lines=6),
        gr.Image(label="Lines found"),
        gr.Textbox(label="Line by line", lines=8),
    ],
    title="inci-lens: reading ingredient lists",
    description=(
        "A TrOCR model fine-tuned on synthetic ingredient lines reads the text of a cropped "
        "photo. It is a research demo: blurry or small text is often misread (about 70% of the "
        "ingredients of hard test photos are found), so check the result against the label."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
