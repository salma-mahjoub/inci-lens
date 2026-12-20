---
license: mit
base_model: microsoft/trocr-base-printed
library_name: transformers
pipeline_tag: image-to-text
tags:
  - ocr
  - trocr
  - cosmetics
  - ingredients
  - inci
language:
  - en
  - fr
model-index:
  - name: inci-lens-trocr-base
    results:
      - task:
          type: image-to-text
        dataset:
          name: inci-lens hand-annotated test photos (80, ingredient list cropped, lines found by RapidOCR)
          type: inci-lens-test
        metrics:
          - type: cer
            value: 0.305
            name: Character error rate
          - type: wer
            value: 0.554
            name: Word error rate
---

# inci-lens TrOCR base: reading lines of cosmetic ingredient lists

`microsoft/trocr-base-printed` fine-tuned to read **one line of text** from a photo of an ingredient
list on a cosmetic or hair product (INCI names such as `SODIUM LAURETH SULFATE`). It is the reader
of the [inci-lens](https://github.com/salma-mahjoub/inci-lens) project, a research project on
reading ingredient lists from photos. Try the whole chain (find the list, read it, describe each
ingredient) in the [demo](https://huggingface.co/spaces/REPLACE_USER/inci-lens-demo); the first
step is the [list detector](https://huggingface.co/REPLACE_USER/inci-lens-list-detector).

## Use

The model reads one text line at a time. To read a whole list, the lines must first be found and
straightened (the project uses RapidOCR for this); the
[demo Space](https://huggingface.co/spaces/REPLACE_USER/inci-lens-demo) does it for you.

```python
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

processor = TrOCRProcessor.from_pretrained("REPLACE_USER/inci-lens-trocr-base")
model = VisionEncoderDecoderModel.from_pretrained("REPLACE_USER/inci-lens-trocr-base")
line = Image.open("line.png").convert("RGB")  # one text line, ideally 64 pixels high
ids = model.generate(processor(images=line, return_tensors="pt").pixel_values, max_length=128)
print(processor.batch_decode(ids, skip_special_tokens=True)[0])
```

Two settings of the project's reading code help: a line may not hold more letters than its width
allows (it stops endless repetitions), and a beam search of 4.

## Training

- **Data:** 30,000 synthetic lines ("hard" level: colours, curvature, tilt, glare, blur, low
  resolution, noise, JPEG). The texts are drawn from real ingredient lists of
  [Open Beauty Facts](https://world.openbeautyfacts.com) (ODbL) and from the official EU glossary of
  ingredient names. The products of the evaluation photos are excluded. Lines are rendered with
  fonts installed on the author's computer; no font is distributed.
- **Training:** 3 epochs, batch 8, learning rate 3e-5, mixed precision, one Kaggle T4 GPU.
- **Validation on synthetic lines:** CER 0.039, WER 0.099 (not a measure of real-photo quality).

## Results on real photos

The ingredient list is already cropped, lines are found with RapidOCR, beam search 4 and a length
cap. The 80 test photos were scored **once**, after all choices were made on 14 development photos
(never used for training).

| Measure | 14 development photos | 80 test photos |
|---|---|---|
| Character error rate (CER) | 0.265 | 0.305 |
| Word error rate (WER) | 0.506 | 0.554 |
| Ingredients found, as read (F1) | 0.63 | 0.62 (precision 0.67, recall 0.58) |
| Ingredients found, after correction with official names (F1) | 0.64 | 0.65 (precision 0.70, recall 0.61) |

On the test photos, 59 items were replaced by an official name and 75% of those replacements were
right. In short, about 6 ingredients in 10 are found and 7 in 10 of those found are correct.

Compared with `microsoft/trocr-small-printed` trained the same way: CER 0.271 and F1 0.62, so the
larger model helps only a little (compared on the development photos only).

## Limits

- Reading is good on sharp, well lit photos (some are read without a mistake) and poor on blurry,
  small, curved or crumpled ones: some photos are barely read at all.
- It reads lines of Latin-alphabet INCI text, not whole photos, and expects a crop around the
  list.
- Fine-tuning on 544 hand-transcribed real lines was tried and did **not** improve the results.
- Do not use it to take decisions about allergies or health: check the label.

## Licence and credits

The model is released under the MIT licence, like its base model. Base model:
[TrOCR](https://arxiv.org/abs/2109.10282) (Li et al., Microsoft). Ingredient texts: Open Beauty
Facts contributors (ODbL).

## Citation

```bibtex
@misc{mahjoub2026incilens,
  author = {Mahjoub, Salma},
  title  = {inci-lens: reading cosmetic ingredient lists from photos},
  year   = {2026},
  url    = {https://github.com/salma-mahjoub/inci-lens}
}
```
