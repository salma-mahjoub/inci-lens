# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-12-20

The web app: [inci-lens-app](https://github.com/salma-mahjoub/inci-lens-app), live at
<https://inci-lens-app.vercel.app>.

### Added
- **`inci_lens.payload.to_payload`**: the analysis as plain JSON (`schema_version` 1), with each
  ingredient's roles in French and English so a client can switch language without a new analysis.
- **`/analyze` endpoint** on the Hugging Face demo, next to the existing page, for the web app.
- Design of the web app: [`docs/web-app-design.md`](docs/web-app-design.md).

### Known limits
- The free ZeroGPU Space gives each visitor without a Hugging Face account a small daily number
  of analyses; the app then says the daily limit is reached.

## [1.0.0] - 2026-12-20

First public release: the models, the full reading chain and a hosted demo.

### Added
- **Ingredient-list detector** (Faster R-CNN): mAP50 0.916 and recall 0.925 on the 80 test photos.
- **Reader** (TrOCR base fine-tuned on synthetic ingredient lines, beam search and length cap):
  character error rate 0.305, word error rate 0.554 on the 80 test photos.
- **Matching to the official INCI names** (EU glossary, similarity threshold 90): ingredient
  precision 0.70, recall 0.61, F1 0.65 on the 80 test photos.
- **Plain-words descriptions** of each ingredient from the EU CosIng functions, in French and
  English, with no language model and no health claim.
- **`inci_lens.analyze`**: the whole chain in one call (photo to answer).
- **Hugging Face**: the reader and the detector with their model cards, and a ZeroGPU demo with
  example photos.
- Hand-made annotations: 94 real photos (list box and full text) with an 80-photo frozen test set,
  and 544 transcribed real lines, with the annotation tools. Synthetic-line generator, training
  notebooks, experiment tracking and the documented negative results.
- MIT licence, citation file, design decisions in [`docs/DECISIONS.md`](docs/DECISIONS.md).

### Known limits
- Blurry, small, curved or crumpled labels are often misread: about 6 ingredients in 10 are found
  and 7 in 10 of those found are right. Always check the label.
- Not medical or allergy advice: a function says what an ingredient can do, not whether it is good
  or bad for you.

## Next
- **1.1.0:** installable web application (PWA, French and English) on top of the demo.
- **2.0.0:** a better reader.

[1.0.0]: https://github.com/salma-mahjoub/inci-lens/releases/tag/v1.0.0
