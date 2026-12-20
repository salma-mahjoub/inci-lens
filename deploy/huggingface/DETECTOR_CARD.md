---
license: bsd-3-clause
library_name: pytorch
pipeline_tag: object-detection
tags:
  - object-detection
  - faster-rcnn
  - cosmetics
  - inci
model-index:
  - name: inci-lens-list-detector
    results:
      - task:
          type: object-detection
        dataset:
          name: inci-lens hand-annotated test photos (80)
          type: inci-lens-test
        metrics:
          - type: mean_average_precision
            value: 0.916
            name: mAP50
          - type: recall
            value: 0.925
            name: Recall at confidence 0.25
---

# inci-lens list detector

Faster R-CNN (torchvision, ResNet-50 FPN v2) that finds the **ingredient list** on the photo of
the back of a cosmetic product. It is the first step of
[inci-lens](https://huggingface.co/REPLACE_USER/inci-lens-trocr-base): find the list, read it,
match the official INCI names, describe each ingredient.

Try the whole chain in the [demo](https://huggingface.co/spaces/REPLACE_USER/inci-lens-demo).

## Use

```python
import torch
from inci_lens.detection.rcnn import build_model  # from the inci-lens code

model = build_model(pretrained=False)
model.load_state_dict(torch.load("best.pt", map_location="cpu"))
```

The weights are a PyTorch `state_dict`. One class (the ingredient list). The code that loads and
runs it is in `inci_lens.detection.rcnn.load_detector`.

## Results

80 hand-annotated photos never used for training, scored once (COCO-style mAP, confidence 0.25):

| Measure | Value |
|---|---|
| mAP50 | 0.916 |
| mAP50-95 | 0.669 |
| Precision | 0.779 |
| Recall | 0.925 |

In the full chain (14 development photos), 10 photos get a well placed box (overlap of 0.7 or
more with the hand-drawn one), one gets none and three get a wrong area.

## Limits

Trained on photos of hair products from Open Beauty Facts; other products, other alphabets or
very blurry photos may not work. The box can include text around the list.

## Licence

Weights and code of the detector: BSD-3-Clause, like torchvision. Training photos come from Open
Beauty Facts contributors (see the project repository for their licences).

## Citation

```bibtex
@misc{mahjoub2026incilens,
  author = {Mahjoub, Salma},
  title  = {inci-lens: reading cosmetic ingredient lists from photos},
  year   = {2026},
  url    = {https://github.com/salma-mahjoub/inci-lens}
}
```
