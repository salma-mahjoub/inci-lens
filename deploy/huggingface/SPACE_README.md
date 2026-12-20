---
title: inci-lens demo
emoji: 🧴
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
---

Test page for inci-lens: upload the photo of the back of a cosmetic product. The ingredient
list is found, read, matched to the official INCI names and each ingredient is described with its
CosIng functions. The models are set by the `READER_ID` and `DETECTOR_ID` variables of the Space;
private models also need the `HF_TOKEN` secret.
