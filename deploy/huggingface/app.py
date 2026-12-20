"""Test page of inci-lens: a photo of a product in, the plain-words answer out.

The whole chain runs: find the ingredient list, read it, match the official INCI names, describe
each ingredient with its CosIng functions. Run on Hugging Face Spaces (ZeroGPU) or here:

    uv run --extra ocr --extra trocr --extra train --with gradio python deploy/huggingface/app.py

Models: the reader and the list detector come from the Hub repositories named by the variables
READER_ID and DETECTOR_ID (a private repository needs the Space secret HF_TOKEN); without them the
local folders `models/...` are used.
"""

import os
from pathlib import Path

import cv2
import gradio as gr
import torch

from inci_lens.analyze import load_analyzer

try:
    import spaces  # present on Hugging Face Spaces; gives a GPU only while `run` is running

    on_gpu = spaces.GPU(duration=90)
except ImportError:  # running here: no GPU service, everything stays on the CPU
    on_gpu = lambda function: function  # noqa: E731


def local_or_hub(variable: str, default: str, filename: str | None = None) -> str:
    """The Hub repository named by `variable` (downloaded), else the local `default`."""
    repo = os.environ.get(variable)
    if not repo:
        return default
    from huggingface_hub import hf_hub_download, snapshot_download

    if filename:
        return hf_hub_download(repo, filename)
    return snapshot_download(repo)


READER = local_or_hub("READER_ID", "models/trocr-base/best")
DETECTOR = local_or_hub("DETECTOR_ID", "models/rcnn-baseline/best.pt", "best.pt")
# ZeroGPU: put the models on "cuda" at start-up (the GPU is emulated until `run` is called).
analyzer = load_analyzer(READER, Path(DETECTOR), "cuda" if torch.cuda.is_available() else "cpu")


@on_gpu
def run(photo, language: str, beams: int):
    """Photo (RGB) in; the answer, the photo with the list outlined and the text read out."""
    if photo is None:
        raise gr.Error("Add a photo of the back of a product first.")
    result = analyzer.analyze(cv2.cvtColor(photo, cv2.COLOR_RGB2BGR), beams=int(beams))
    text = result.reading.text if result.reading else ""
    return result.render(language), result.photo, text


HERE = Path(__file__).parent
EXAMPLES = [[str(path), "fr", 4] for path in sorted((HERE / "examples").glob("*.jpg"))]
ARTICLE = """
**How it works.** A Faster R-CNN finds the ingredient list on the photo, a TrOCR model reads it
line by line, the words are matched to the official INCI names, and each ingredient is described
with its functions from the European Commission's CosIng database. Everything is open: see the
[reader](https://huggingface.co/salma-mahjoub/inci-lens-trocr-base) and the
[list detector](https://huggingface.co/salma-mahjoub/inci-lens-list-detector).

**Limits.** Blurry, small or curved labels are often misread; the answer says what was recognised,
not what is in the product. Not medical or allergy advice: always check the label.

**Privacy.** Photos are processed in memory to answer and are not kept by this demo.

**Example photos:** Open Beauty Facts contributors, licence CC BY-SA
([3564700091449](https://world.openbeautyfacts.org/product/3564700091449),
[4902430333597](https://world.openbeautyfacts.org/product/4902430333597),
[3564700193358](https://world.openbeautyfacts.org/product/3564700193358),
[7391681038455](https://world.openbeautyfacts.org/product/7391681038455),
[00036768](https://world.openbeautyfacts.org/product/00036768)).
Ingredient functions: European Commission, CosIng.
"""

demo = gr.Interface(
    fn=run,
    inputs=[
        gr.Image(type="numpy", label="Photo of the back of a product"),
        gr.Radio(["fr", "en"], value="fr", label="Answer language"),
        gr.Slider(1, 4, value=4, step=1, label="Beam search (1 = fast, 4 = more careful)"),
    ],
    outputs=[
        gr.Markdown(label="What is in this product"),
        gr.Image(label="Ingredient list found"),
        gr.Textbox(label="Text read (before matching)", lines=6),
    ],
    title="inci-lens: what is in this product?",
    description=(
        "Photo of a cosmetic label → the ingredient list is found, read, matched to the official "
        "INCI names and each ingredient is described with its CosIng functions. It is a research "
        "demo: on hard test photos about 6 ingredients in 10 are found and 7 in 10 of those found "
        "are right, so check the result against the label."
    ),
    article=ARTICLE,
    examples=EXAMPLES,
    cache_examples=False,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
