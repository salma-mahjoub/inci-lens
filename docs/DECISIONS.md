# Design decisions

The choices that shaped the project, and why. Results are in the [README](../README.md).

## Rigour

- A product never appears in both training and test data.
- The test set (80 hand-annotated photos) was frozen before any model was trained, and each final
  model was scored on it once. Choices were made on 14 development photos and on validation sets.
- Failures and negative results are reported along with the results.
- Evaluation sets are frozen in [`splits/`](../splits): 80 annotated test photos (list box and
  checked text, so detection and reading errors can be measured separately), 20 reserves, 200 for
  validation, the rest for end-to-end testing.

## Data

- **Products and photos:** Open Beauty Facts (ODbL for the data, CC BY-SA for the photos).
  A product text is usable when at least 70% of its items are official INCI names. Photos are
  excluded only when their short side is under 150 pixels: blur and brightness measures did not
  predict readability, so they are kept for the robustness analysis instead.
- **Official names:** the EU glossary of common ingredient names (Decision (EU) 2025/1175), because
  CosIng offers no bulk export of its inventory.
- **Ingredient functions:** the CosIng inventory of the European Commission (30,080 entries, 99%
  with a function, 81 different functions), through a public copy on Hugging Face
  (`nad949/CosIng`, March 2025). It covers 94% of the ingredients of the 80 test lists; the rest are
  "fragrance" wordings and misspellings. A function says what an ingredient can do in a product,
  not that it is good or safe, so the answer text is built from these data only (no language
  model) and says nothing about health.
- **Detection data:** the crop rectangles that Open Beauty Facts contributors drew around
  ingredient lists (2,875 boxes, evaluation products excluded). The Roboflow "Ingredients label"
  dataset named in the first plan contains photos of dishes, not labels, so it was not used.
- **Synthetic text lines** imitate real writing: items are drawn from the spellings found in real
  lists (evaluation products excluded) plus 30% of rare names from the glossary, and a line is cut
  from a whole list wrapped at a random width. The two levels of the experiment share texts, fonts
  and sizes: "simple" is black on white, "realistic" adds colour, curvature, tilt, contrast loss,
  glare, blur, low resolution, noise and compression. No font is distributed.

## Models

- **List detector:** the torchvision Faster R-CNN is served; YOLO is only used for experiments.
  On the final test the two are about equal (mAP50 0.916 and 0.912), and YOLO's AGPL-3.0 licence
  would oblige the application to be AGPL too.
- **Reader:** TrOCR base fine-tuned on synthetic lines, with beam search 4 and a length cap that
  stops endless repetitions. Reading is a known weak point (about 6 ingredients in 10 found); the
  application says what was recognised and asks the user to check the label.
- **Matching:** read text is matched to official names only above a similarity of 90, high on
  purpose: a wrong name is worse than a missed one. Corrections are suggestions, not facts.
- **Not retained:** fine-tuning the reader on 544 hand-transcribed real lines (no gain), a line
  detector trained on synthetic paragraphs (worse than RapidOCR), `no_repeat_ngram_size` (hurt).

## Licence

The code is MIT. The detector is BSD-3-Clause (torchvision), the reader MIT (like
`microsoft/trocr-base-printed`). Credits are in the README.

## Git conventions

- One branch per task (`feat/...`, `data/...`, `docs/...`), merged into `main` through a pull request
  with a merge commit.
- [Conventional Commits](https://www.conventionalcommits.org/) messages.
- No data or model weights in Git.
