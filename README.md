# inci-lens

**What is in this hair or cosmetic product?** Take a photo of the back of the label: inci-lens
finds the ingredient list, reads it, matches the words to the official INCI names and says in plain
words what each ingredient is for.

[**Try the web app**](https://inci-lens-app.vercel.app) ·
[Demo page](https://huggingface.co/spaces/salma-mahjoub/inci-lens-demo) ·
[Reader model](https://huggingface.co/salma-mahjoub/inci-lens-trocr-base) ·
[List detector](https://huggingface.co/salma-mahjoub/inci-lens-list-detector)

![The demo on a shampoo label: the list is found, read and each ingredient is described](docs/images/demo.png)

<!-- Demo video: coming soon. -->

## Research question

Do realistic synthetic data (blur, glare, curvature) improve text recognition on real cosmetic
labels? The reader is trained on synthetic text lines and tested on 80 hand-annotated real photos
that were never used for training and were scored once.

## Built on hand-made data

The results can be trusted because the evaluation data were made by hand, one photo at a time:

- **94 real label photos annotated by hand**: a box drawn around the ingredient list and the full
  text typed as printed (over 4,200 words). 80 of them form the frozen test set, 14 are kept for
  development. This lets detection errors and reading errors be measured separately.
- **544 real text lines transcribed by hand** from 106 products, used to test whether fine-tuning
  on real lines helps (it did not, which is reported as a negative result).
- Two annotation tools built for the project ([`inci_lens.annotation`](src/inci_lens/annotation)),
  and the annotations themselves are versioned in [`annotations/`](annotations).

## How it works

```
photo -> 1. find the ingredient list   (Faster R-CNN)
      -> 2. find and straighten lines  (RapidOCR detector, orientation fix)
      -> 3. read each line             (TrOCR base, fine-tuned on synthetic lines)
      -> 4. match the official names   (EU INCI glossary, fuzzy matching)
      -> 5. describe each ingredient   (EU CosIng functions, in plain words)
```

## Results

Final scores on the 80 test photos, each model scored once:

| Step | Measure | Value |
|---|---|---|
| 1. List detector | mAP50 / recall | 0.916 / 0.925 |
| 3. Reader (list already cropped) | character / word error rate | 0.305 / 0.554 |
| 4. Ingredients found after matching | precision / recall / F1 | 0.70 / 0.61 / 0.65 |

About 6 ingredients in 10 are found and 7 in 10 of those found are right. With the detector
instead of a hand-drawn box, 14 development photos give an F1 of 0.59 (0.64 with the box): the
detector places the box well on 10 photos, misses one list and picks a wrong area on three.

## Limits

Blurry, small, curved or crumpled labels are often misread, and some photos are barely read at all.
Fine-tuning on 544 hand-transcribed real lines did not help. The answer therefore tells what was
recognised on the photo, not what is in the product: check the label. The detailed experiments,
including the negative results, are below.

## Scope

inci-lens gives no diagnosis, no health advice and no good/bad rating. A regulated ingredient is not
necessarily dangerous, and presence in CosIng does not mean an ingredient is approved or safe.

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pre-commit install
uv run pytest
```

## Method and experiments

The sections below document how each step was built and compared.

## Data

Data files are not versioned. Place them in `data/raw/`:

| File                      | Source                                                                                              | Licence      |
| ------------------------- | --------------------------------------------------------------------------------------------------- | ------------ |
| `beauty.parquet`          | [Open Food Facts product database](https://huggingface.co/datasets/openfoodfacts/product-database)  | ODbL         |
| `inci_glossary_2025.mhtml`| [Decision (EU) 2025/1175](https://eur-lex.europa.eu/eli/dec_impl/2025/1175/oj/eng), saved as MHTML  | EU reuse     |

For the detection boxes, also download the
[Open Beauty Facts export](https://static.openbeautyfacts.org/data/openbeautyfacts-products.jsonl.gz)
(ODbL) into `data/raw/openbeautyfacts-products.jsonl.gz`. Photos are under CC BY-SA.

Then print the selection funnel:

```bash
uv run python -m inci_lens.data.obf
```

## Synthetic text lines

Training lines for text recognition are generated at three levels of realism (`simple`,
`realistic`, `hard`), with the same texts and typesetting at every level. `hard` adds stronger
curvature, tilt, perspective, smaller text and slivers of neighbouring lines:

```bash
uv run python -m inci_lens.synthetic.pool
uv run python -m inci_lens.synthetic.generate --count 200
```

The second command also writes `data/synthetic/preview.png`, a comparison of the levels.
Fonts are read from the system, so generation needs macOS fonts; the images are never versioned.

## Hand-annotated test set

80 photos of the frozen split are annotated by hand: a box around the ingredient list and the
text as printed. This separates detection errors from reading errors.

```bash
uv run python -m inci_lens.annotation.prepare   # downloads the original photos
uv run python -m inci_lens.annotation.server    # then open http://localhost:8765
```

Annotations are saved after every photo in `annotations/test_annotated_v1.json`; stop and resume
at any time. Reserves replace the photos marked "Not a photo".

## Detection training

```bash
uv run python -m inci_lens.detection.dataset            # YOLO dataset, split by product
uv run --extra train python -m inci_lens.detection.train --epochs 3 --fraction 0.1 --name smoke
uv run python -m inci_lens.detection.pack               # zip for Colab (photos shrunk to 1280 px)
```

Quick checks run locally; the real run uses `notebooks/train_detection_colab.ipynb` on a T4 GPU.
Every run writes `run_config.json` (arguments, library versions, seed, validation scores) next to
its weights. Horizontal flips are off: mirrored text is not a real photo.

### Comparing detectors

Both detectors are scored by the same code (`detection/metrics.py`: COCO-style mAP, precision
and recall at confidence 0.25), never by each library's own numbers.

```bash
uv run --extra train python -m inci_lens.detection.train_rcnn   # Faster R-CNN (torchvision)
uv run --extra train python -m inci_lens.detection.evaluate --model yolo --weights models/yolo/best.pt
```

The validation split is for choices. The 80 hand-annotated photos are scored once per finished
model with `--split test --final`.

### Reading baseline

Reference score for the reading step: [RapidOCR](https://github.com/RapidAI/RapidOCR) (PaddleOCR
models, run with ONNX) reads the 80 test photos cropped with the boxes drawn by hand, so the score
measures reading only. The result is compared with the checked text (case and spacing ignored).

```bash
uv run --extra ocr python -m inci_lens.reading.baseline --final
```

| Reader   | CER   | WER   | Photos with no text found |
|----------|-------|-------|---------------------------|
| RapidOCR | 0.452 | 0.618 | 3 of 80                   |

The mean hides two groups: 18 photos are read almost right (CER under 0.10), while 20 are mostly
failed (CER of 0.80 or more), often small, low-resolution or rotated crops, with nothing or a few
words read. The own readers (CRNN, TrOCR) are compared against this score, and the synthetic data
experiment checks whether realistic lines help on the failing group.

### Training the line readers

A small CRNN (convolutions, then a bidirectional LSTM, trained with the CTC loss) reads one text
line at a time. It is trained three times on the same texts (30,000 lines, 20 epochs, same seed),
on `simple`, `realistic` and `hard` lines, to measure what the realistic degradation brings.

```bash
uv run python -m inci_lens.synthetic.generate --count 30000 --output data/synthetic_train
uv run python -m inci_lens.reading.pack      # data/lines_colab.zip, grey lines 32 px high
```

Upload the archive to Google Drive (`MyDrive/inci-lens/`) and run
`notebooks/experiments/train_reading_colab.ipynb`, or upload `pack --levels hard --output data/lines_hard.zip`
as a Kaggle dataset and run `notebooks/experiments/train_reading_kaggle.ipynb` (free T4 GPU). A quick local check: `uv run --extra train python -m
inci_lens.reading.train_crnn --data data/synthetic/realistic --epochs 5 --name smoke`.

### Reading real photos with the own readers

`inci_lens.reading.pipeline` cuts the same hand-drawn box as the baseline, finds the text lines with
the RapidOCR detector (detection only), straightens each line, reads it with the CRNN and joins the
lines from top to bottom. The three readers share the same line detector.

```bash
uv run --extra ocr python -m inci_lens.reading.pipeline --model models/crnn-hard --split dev
```

Final test (80 photos, each model scored once):

| Reader                     | CER   | WER   | Empty | CER < 0.10 | CER >= 0.80 |
|----------------------------|-------|-------|-------|------------|-------------|
| RapidOCR (own detector)    | 0.452 | 0.618 | 3     | 18         | 20          |
| CRNN trained on `realistic`| 0.487 | 0.771 | 2     | 11         | 25          |
| CRNN trained on `hard`     | 0.470 | 0.714 | 2     | 12         | 24          |
| `realistic`, permissive detector | 0.430 | 0.776 | 2 | 11         | 13          |
| `hard`, permissive detector      | 0.412 | 0.739 | 2 | 15         | 15          |

On the 14 spare photos the CRNN trained on `simple` lines reads almost nothing (CER 0.99) although
its synthetic validation CER is 1.3%: it never saw a degraded line. The realism of the synthetic
lines is what lets the reader work on real photos (`realistic` 0.553, `hard` 0.533 on those 14).
Between `realistic` and `hard` the gap on the test set (0.017 CER) is within noise. No CRNN beats
RapidOCR. The scores of all readers are close photo by photo: when the detector finds few lines,
nobody can read the rest, so line detection is the main limit, not the reader.

Line detection was tried on the 14 spare photos only (CRNN `hard`, CER):

| Line cutting                                              | CER   | Empty |
|-----------------------------------------------------------|-------|-------|
| RapidOCR detector, default thresholds                     | 0.533 | 1     |
| RapidOCR detector, `--permissive` (low thresholds, large) | 0.468 | 0     |
| Ink profile (`reading.segment`, `--lines profile`)        | 1.096 | 0     |
| Own YOLO line detector, conf 0.25 / iou 0.7 (`--lines yolo`) | 0.554 | 0  |
| Own YOLO line detector, conf 0.4 / iou 0.3                | 0.497 | 0     |

Low thresholds help (the default detector finds 1 or 2 boxes in a dense paragraph, the permissive
one 5 to 10), but the ink profile fails: on curved, tilted labels with a textured background the
row profile is too blurred to give the line spacing, and each band holds two lines. A trained line
detector is the next option. On the test set (second final pass, `--permissive`, each model scored once more) the CRNN trained
on `hard` reaches CER 0.412, below RapidOCR (0.452), but its WER (0.739) stays above (0.618).

### Own text-line detector (negative result so far)

`yolo26n-obb` was trained for 40 epochs on 2,700 synthetic paragraphs (`notebooks/experiments/train_lines_kaggle.ipynb`,
`models/line-yolo`). On the synthetic validation paragraphs it is nearly perfect (mAP50 0.990,
mAP50-95 0.832, precision 0.998, recall 0.999), but on the 14 spare photos it is worse than the
RapidOCR detector with low thresholds (CER 0.468 with the CRNN `hard`):

| Reader (YOLO lines, conf 0.25, iou 0.7) | CER   | WER   |
|-----------------------------------------|-------|-------|
| CRNN `realistic`                        | 0.599 | 1.314 |
| CRNN `hard`                             | 0.554 | 1.167 |
| TrOCR `hard`                            | 0.526 | 0.924 |

Looking at the boxes: on real photos the rectangles overlap each other and straddle two text
lines, and their angle is sometimes wrong on strongly tilted or curved labels (a WER above 1 means
many inserted words). Raising the confidence to 0.4 and lowering the duplicate threshold to 0.3
helps (CER 0.497 with the CRNN `hard`) but does not catch up. The synthetic paragraphs are too
unlike the real photos in angle, curvature and font width: a good synthetic score says little
about real photos, which is the point of the research question. The settings were tried on the 14
spare photos only; the test set was not scored with this detector.

### Fine-tuned TrOCR

`microsoft/trocr-small-printed` (62 M parameters) was fine-tuned on the same 30,000 `hard` lines
(5 epochs on a Kaggle T4, `notebooks/experiments/train_trocr_kaggle.ipynb`; lines are packed at height 64
because the processor resizes every line to 384x384). Synthetic validation CER is 0.037, against
0.052 for the CRNN. On the 14 spare photos with the permissive detector:

| Reader                 | CER   | WER   | Empty |
|------------------------|-------|-------|-------|
| RapidOCR               | 0.507 | 0.649 | 1     |
| CRNN `hard`            | 0.468 | 0.760 | 0     |
| TrOCR `hard`           | 0.465 | 0.749 | 0     |

TrOCR reads synthetic lines better but gains nothing on real photos: the difference with the CRNN
is within noise on 14 photos, while the lines are badly cut and tall crops are read sideways. It
was scored on the test set only later, with those crops turned upright (see below).

### Synthetic paragraphs for a text-line detector

Line detection is the limit of the reading pipeline, and no real photo has line boxes. The
synthetic generator therefore also draws whole paragraphs: `inci_lens.synthetic.paragraphs`
typesets a list line by line (so each line's place is known), then bends, tilts and blurs it like
a photo. The geometry is replayed on a mask, so the labels follow the text: one rotated rectangle
per line, in the YOLO oriented-box format (rectangles of tilted neighbouring lines would overlap if
drawn upright).

```bash
uv run python -m inci_lens.synthetic.paragraphs --count 3000 --preview 12
```

`--preview` writes the same pictures with the rectangles drawn, to check the labels by eye.

### Pseudo-labelled real crops for the line detector

Real photos have no line boxes, so `inci_lens.detection.pseudo_lines` uses the permissive
RapidOCR detector as the annotator on the training crops of the detection set (the products of
the dev and test sets are never in it). A crop is kept only if the lines look like those of one
list: at least 4 lines, no overlapping boxes, similar heights, flat shapes, and every line read
by RapidOCR with a high confidence (a blurred texture or a barcode gets boxes but is read badly).
On the 2,825 crops, 967 pass (837 train, 130 val); the rest are left out rather than learned wrongly.

```bash
uv run --extra ocr python -m inci_lens.detection.pseudo_lines --zip data/lines_real.zip
```

`notebooks/experiments/train_lines_mixed_kaggle.ipynb` trains the detector on these crops mixed with the
synthetic paragraphs. The labels are RapidOCR's own, so this detector can at best match it on the
lines it finds; the hope is that it cuts the lines it merges or misses, because it also learned
from the clean synthetic labels.

Result (`models/line-yolo-mixed`, 40 epochs; validation of the mixed set: mAP50 0.979, mAP50-95 0.823,
precision 0.986, recall 0.977). On the 14 spare photos, CER / WER of each reader with the lines
found by this detector (conf 0.1, iou 0.5), against the permissive RapidOCR detector:

| Reader        | RapidOCR lines (CER / WER) | Mixed YOLO lines (CER / WER) |
|---------------|----------------------------|------------------------------|
| CRNN `realistic` | 0.461 / 0.745           | 0.469 / 0.812                |
| CRNN `hard`   | 0.468 / 0.758              | 0.462 / 0.796                |
| TrOCR `hard`  | 0.465 / 0.749              | 0.491 / 0.779                |

Mixing real crops fixed what the synthetic-only detector got wrong: the WER dropped from 1.17 to
0.80 (no more overlapping boxes inserting words) and the CER from 0.55 to 0.46. But it only ties
RapidOCR, as expected from labels that come from RapidOCR. The confidence threshold matters a lot
(CRNN `hard`, CER): 0.4 misses lines (4 photos read as empty, 0.541), 0.25 gives 0.511, 0.1 gives
0.462, 0.05 gives 0.524. The settings were chosen on the 14 spare photos only, so a difference of
0.01 is noise; the test set was not scored with this detector.

Taken together, three ways of cutting lines (RapidOCR with low thresholds, a detector trained on
synthetic paragraphs, a detector trained on synthetic plus pseudo-labelled real crops) all end
around CER 0.46 on these photos, and the three readers (CRNN `realistic`, CRNN `hard`, TrOCR)
stay within 0.03 of each other. The remaining errors are not about the line cutter or the reader
alone: blur, glare, tiny text and vertical text are in the crops themselves.

### Why do some photos fail?

`inci_lens.reading.failures` measures every annotated photo (crop size, tall or wide, sharpness,
contrast, glare, dark background, line count, line height, tilt) and relates it to the error of
two readers (CRNN `hard` and RapidOCR), using the result files that already exist: nothing new is
scored on the test set. It also writes a sheet with the worst crops.

```bash
uv run --extra ocr python -m inci_lens.reading.failures
```

Findings on the 94 photos (34 have a CER above 0.6 with the CRNN `hard`):

- **No simple measure explains the failures.** Spearman correlations with the error stay below
  0.35 in absolute value: crop width (-0.31) and sharpness (-0.25) matter a little, contrast,
  glare, dark backgrounds and the number of lines not at all.
- **Tall crops are much worse.** 20 crops are taller than wide (text running along the bottle):
  CRNN CER 0.74 against 0.37 for the 74 wide ones (RapidOCR 0.58 against 0.44). Half of the tall
  crops fail, but they are only a third of all failures.
- **Most failures are not missed lines.** Of the 34 bad photos, 23 have a read text about as long as
  the truth but garbled (only 12% of the truth words are found, against 75% on the well-read
  photos): the lines are found and the letters are read wrongly. 10 are under-read (lines
  missed, half of them on tall crops) and 1 is over-read (the box holds more than the list).
- So the biggest lever is the reader on real degraded text, then tall crops (rotate the crop
  before reading), then line detection.

Limits: the analysis uses the test photos for diagnosis only; any fix must be tried on the 14
spare photos or on new photos, not tuned on the test set.

### Turning tall crops upright

`--orient` (pipeline and baseline) tries the two quarter turns of a crop taller than wide and keeps
the one RapidOCR reads best (characters weighted by confidence), only if it clearly beats the crop
as it is (`reading/orient.py`). On the 14 spare photos (permissive detector), 2 crops are turned:

| Reader           | CER before / after | WER before / after |
|------------------|--------------------|--------------------|
| RapidOCR         | 0.507 / 0.482      | 0.649 / 0.647      |
| CRNN `realistic` | 0.461 / 0.372      | 0.745 / 0.697      |
| CRNN `hard`      | 0.468 / 0.358      | 0.758 / 0.665      |
| TrOCR `hard`     | 0.465 / 0.280      | 0.749 / 0.533      |

The gain comes from only 2 photos, so its size is uncertain. It also shows that the turned crops
had hidden the difference between the readers: once they are upright, TrOCR is clearly ahead on
these photos. The idea came from the failure analysis, which looked at the test photos, so a test
score with `--orient` is slightly optimistic for this choice.

### Final test with tall crops turned upright

Each configuration scored once on the 80 test photos:

| Reader                                        | CER   | WER   | Empty | CER < 0.10 | CER >= 0.80 |
|-----------------------------------------------|-------|-------|-------|------------|-------------|
| RapidOCR                                      | 0.452 | 0.618 | 3     | 18         | 20          |
| RapidOCR, `--orient`                          | 0.412 | 0.592 | 1     | 20         | 17          |
| **TrOCR `hard`, `--permissive --orient`**     | 0.320 | 0.575 | 0     | 21         | 9           |

Against RapidOCR with the same rotation, TrOCR lowers the CER by 0.092 (95% bootstrap interval on
the photos: 0.043 to 0.143) and is better on 43 photos, worse on 31. The WER difference (0.017,
interval -0.044 to 0.075) is not significant: whole words are read about as often.

Read with care: the idea of turning crops came from the failure analysis of these test photos, so
both `--orient` scores are slightly optimistic. TrOCR without rotation was never scored on the test
set, so its gain cannot be split between the reader and the rotation. The TrOCR pipeline still uses
RapidOCR to find the lines and to choose the rotation.

### Correcting the read text with the official names

`inci_lens.reading.correct` cuts the read text into ingredients and replaces one that is not an
official name by the closest name of the glossary, when they are similar enough. It works on the
result files and scores ingredient by ingredient:

```bash
uv run python -m inci_lens.reading.correct --results runs/reading/trocr-hard_dev_permissive_orient.json
```

On the 14 spare photos (F1 of the ingredients found; "right" is the share of the replacements that
are on the checked list):

| Threshold | TrOCR F1 | TrOCR right | RapidOCR F1 | RapidOCR right |
|-----------|----------|-------------|-------------|----------------|
| none      | 0.549    |             | 0.449       |                |
| 70        | 0.622    | 0.42        | 0.526       | 0.67           |
| 80        | 0.602    | 0.40        | 0.520       | 0.71           |
| 90        | 0.581    | 0.53        | 0.495       | 0.83           |

A lower threshold raises the F1 but invents ingredients: replacing an item that was already wrong
costs nothing to that score, while the user would see an ingredient that is not in the product.
The default is therefore 90. Some replacements counted as wrong are right spellings of a name
that is misprinted on the label or in the checked text. Even at 90, the application should show a
corrected name as a suggestion, not as a fact.

Final score on the 80 test photos, scored once with the best reader (TrOCR base trained on
synthetic lines, lines found with RapidOCR, orientation fix, beam search 4, length cap):

| | CER | WER | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Text as read | 0.305 | 0.554 | 0.667 | 0.58 | 0.62 |
| Corrected at threshold 90 | | | 0.695 | 0.61 | 0.65 |

About 6 ingredients in 10 are found and 7 in 10 of those found are right (75% of the replaced
names are right). The result on the test photos is close to the one on the 14 development photos
(F1 0.64), so the choices did not overfit them. This is the limit of the project: blurry, small or
curved labels are often misread, so the application has to flag a low reliability and ask the user
to check the label.

### The whole chain: `analyze` and the Hugging Face demo

`inci_lens.analyze` runs the five steps on a photo of a product (list detector, reading, official
names, CosIng functions). `deploy/huggingface/` holds the Gradio demo built on it, the model cards
and `publish.py`, which sends the reader, the detector and the demo to Hugging Face. The demo runs
on a free ZeroGPU Space and can also be run here. The same Space has an `/analyze` endpoint that
returns the answer as JSON (see `inci_lens.payload`): it serves the installable web app,
[inci-lens-app](https://github.com/salma-mahjoub/inci-lens-app) (French and English, light and
dark, made for phones).

```bash
uv run --extra ocr --extra trocr --extra train --with gradio python deploy/huggingface/app.py
```

On the 14 development photos the chain gives an F1 of 0.59 with the detector, against 0.64 with
the hand-drawn box.

### What each ingredient is for

```bash
uv run python -m inci_lens.roles.answer --text "Aqua, Glycerin, Phenoxyethanol" --language en
```

The ingredients found on a label are matched to the official names, then described with their
CosIng functions (`data/raw/cosing/cosing_inventory.csv`, not versioned) in plain words. Nothing is
written by a language model, so each sentence can be checked in CosIng.

### Real transcribed lines

The readers learned from synthetic lines only. To fine-tune TrOCR on real ones, lines are cut from
training photos (never from the dev or test products) and transcribed by hand in a local page:

```bash
uv run --extra ocr --extra trocr python -m inci_lens.annotation.lines_prepare --model models/trocr-hard/best
uv run python -m inci_lens.annotation.lines_server   # http://localhost:8766
```

The answers go to `annotations/real_lines_v1.json`; the line pictures stay in `data/`.

## Experiment tracking

Trainings and evaluations are logged with [MLflow](https://mlflow.org) in a local SQLite store
(`runs/mlflow.db`, not versioned). Runs made on Kaggle or Colab write a `run_config.json`; import
everything found on disk (importing twice does not duplicate), then open the interface:

```bash
uv run --extra track python -m inci_lens.tracking import
uv run --extra track mlflow ui --backend-store-uri sqlite:///runs/mlflow.db
```

The scripts also take `--track` to log a run as it finishes (`train_crnn`, `train_trocr`,
`detection.train`, `reading.pipeline`). Experiments: `reading-training` (arguments, the score of
each epoch), `reading-evaluation` (CER and WER per reader, split and line detector), `detection`.

## Licence and credits

The code is released under the [MIT licence](LICENSE). The models: the reader is MIT (like
`microsoft/trocr-base-printed`), the list detector is BSD-3-Clause (like torchvision). Data and
credits: product photos and names from [Open Beauty Facts](https://openbeautyfacts.org)
(photos CC BY-SA, database ODbL), official INCI names from Decision (EU) 2025/1175, ingredient
functions from the European Commission's CosIng database. Cite the project with
[CITATION.cff](CITATION.cff).

## Notebooks

GPU training runs on free Colab or Kaggle notebooks, one per model:

| Notebook | Trains |
|---|---|
| [`train_detection_colab`](notebooks/train_detection_colab.ipynb) | the ingredient-list detector |
| [`train_trocr_base_kaggle`](notebooks/train_trocr_base_kaggle.ipynb) | the reader served by the demo (TrOCR base) |
| [`experiments/`](notebooks/experiments) | the other readers and line detectors compared in the sections above, including the negative results (CRNN, TrOCR small, fine-tuning on real lines, line detectors) |

## Design decisions

See [docs/DECISIONS.md](docs/DECISIONS.md) for the choices behind the data, the models and the
licence.
