# Roadmap

## Phases

| Days | Phase                                           | Deliverable                              |
| ---- | ----------------------------------------------- | ---------------------------------------- |
| 0    | Scoping and project setup                       | Repository, tooling, CI                  |
| 1-3  | Data: counting, licences, cleaning, synthetic   | Datasets ready, test set frozen          |
| 4-6  | Ingredient list detection                       | YOLO vs Faster R-CNN comparison          |
| 7-9  | Text recognition                                | CRNN vs TrOCR, effect of synthetic data  |
| 10   | Robustness and end-to-end evaluation            | Scores and error analysis                |
| 11-13| API, web interface, CosIng lookup, deployment   | Working demo                             |
| 14   | Documentation and video                         | Public release                           |

If time runs short, keep recognition and the synthetic data experiment, and drop Faster R-CNN.

## Experiments

| Experiment     | Comparison                                              | Metric                        |
| -------------- | ------------------------------------------------------- | ----------------------------- |
| Detection      | YOLO vs Faster R-CNN                                    | IoU, mAP (food label test)    |
| Recognition    | CRNN from scratch vs fine-tuned TrOCR (ref. PaddleOCR)  | CER                           |
| Synthetic data | Plain vs degraded rendering                             | CER gain on real photos       |
| Robustness     | Clean vs difficult photos                               | Score drop                    |
| End to end     | Photo to final ingredient list                          | Precision, recall             |

## Rigour rules

- A product never appears in both training and test data.
- The test set is frozen before any model is trained.
- Failures are reported along with results.

## Day 1 gates

- At least 300 usable hair products in Open Beauty Facts. Otherwise widen to all cosmetics; if that
  is still not enough, revisit the project.
- Licence and quality of the detection dataset checked. (Failed for the first dataset, see
  Decisions.)

## Decisions

- Ingredient functions come from the CosIng inventory (30,080 entries, 99% with a function, 81
  different functions). CosIng has no bulk export on the official site, so the file is a public copy
  on Hugging Face (`nad949/CosIng`, March 2025, no licence stated), kept in `data/raw/cosing/` and not
  versioned. To do before release: check a dozen entries against the official site and credit
  the European Commission. It covers 94% of the ingredients of the 80 annotated test lists (the
  rest: "fragrance" wordings and misspellings). A function says what an ingredient can do in a
  product, not that it is good or safe, so the answer text is built from these data only (no
  language model) and says so.
- Official names come from the EU glossary of common ingredient names (Decision 2025/1175), because
  CosIng offers no bulk export of its inventory.
- A product text is usable when at least 70% of its items are official names.
- Photos are excluded only when their short side is under 150 pixels. Blur and brightness measures
  did not predict readability, so they are recorded for the robustness analysis instead.
- Some images are digital renderings or screenshots, not photos. Exclude them from the real test set
  when annotating it.
- Evaluation sets are frozen in [`splits/obf_v1.csv`](../splits/obf_v1.csv): 80 photos annotated by
  hand (list box and checked text, so that detection and recognition errors can be measured
  separately), 20 reserves, 200 for validation, and the rest for end-to-end testing. Barcodes and
  photo addresses come from Open Beauty Facts (ODbL).
- The detection dataset named in the first plan (Roboflow "Ingredients label") contains photos of
  dishes, not labels, so it is not used. Detection is trained on the crop rectangles that Open Beauty
  Facts contributors drew around ingredient lists on the original photos (2,875 boxes, products of
  the evaluation sets excluded, about 15% rotated; the export mixes two photo layouts, both are read). A visual check of 16 rotated photos showed
  well placed boxes, some of them loose.
- Planned external detection test: the 180 images of the Roboflow "Ingredient Label" dataset
  (CC BY 4.0, one class), to measure how detection transfers to other packages.
- Synthetic lines imitate real writing: items are drawn from the spellings found in real lists
  (products of the evaluation sets excluded), plus 30% of rare names taken uniformly from the
  glossary. A line is cut out of a whole list wrapped at a random width.
- The two levels of the synthetic experiment share texts, fonts and sizes. "Simple" is black on
  white; "realistic" adds colours, curvature, tilt, contrast loss, glare, blur, low resolution,
  noise and JPEG compression. Known gaps: plain backgrounds, no neighbouring lines in the crop.

## Open decisions

- Repository licence, to settle at the end of the project, when the repository goes public.
  Ultralytics YOLO is AGPL-3.0: serving it in a public app means offering the app's source under
  the same licence. Plan: keep the detector behind an interface. Validation favoured YOLO, but the
  final test shows the two detectors about equal (see below), so nothing forces AGPL-3.0: the
  torchvision Faster R-CNN (BSD) stays a serious option for a permissive licence. Decide at the
  end, on speed, size and the other results.

## Detection results (shared metrics, confidence 0.25)

| Model        | Split                | mAP50 | mAP50-95 | Precision | Recall |
|--------------|----------------------|-------|----------|-----------|--------|
| YOLO26n      | validation (429)     | 0.879 | 0.586    | 0.822     | 0.835  |
| Faster R-CNN | validation (429)     | 0.821 | 0.526    | 0.703     | 0.809  |
| YOLO26n      | final test (80)      | 0.912 | 0.681    | 0.854     | 0.875  |
| Faster R-CNN | final test (80)      | 0.916 | 0.669    | 0.779     | 0.925  |

Faster R-CNN was trained once (20 epochs, no tuning). Validation boxes are contributor crops, some
of them loose; test boxes were drawn by hand on upright photos, which explains the higher
mAP50-95. The test set has only 80 boxes: one box is 1.25 points of precision or recall, so
differences of a few points are noise. Reading: the detectors are comparable; YOLO is more precise
(fewer false boxes), Faster R-CNN finds slightly more lists. Each model was scored once on the
test set.

## Reading results (final test, 80 photos, each model scored once)

| Reader                       | CER   | WER   |
|------------------------------|-------|-------|
| RapidOCR (own line detector) | 0.452 | 0.618 |
| CRNN, `realistic` lines      | 0.487 | 0.771 |
| CRNN, `hard` lines           | 0.470 | 0.714 |

The CRNNs read lines found by the RapidOCR detector. On the 14 spare photos, CRNN `simple` scores
CER 0.99, so synthetic realism is the factor that matters; `hard` vs `realistic` is within noise.
TrOCR (fine-tuned on `hard` lines, synthetic CER 0.037) reaches CER 0.465 / WER 0.749 on the 14
spare photos (permissive detector), the same as the CRNN (0.468): not scored on the test set.
A YOLO oriented-box line detector trained on synthetic paragraphs (mAP50 0.990 on synthetic
validation) does not beat the permissive RapidOCR detector on the 14 spare photos (CER 0.497 to
0.554 against 0.468 with the CRNN `hard`): the synthetic paragraphs do not look enough like real
labels (angle, curvature). Mixing 967 real crops pseudo-labelled by RapidOCR into the training
brings it back to a tie (CRNN `hard` CER 0.462, conf 0.1, iou 0.5, against 0.468): the line
cutter is no longer the only limit. Not scored on the test set. Next: robustness analysis (clean
vs difficult photos), then the app.

Final test with tall crops turned upright (80 photos, each configuration scored once): TrOCR
`hard` CER 0.320 / WER 0.575, against 0.412 / 0.592 for RapidOCR with the same rotation. The CER
gain is significant (bootstrap), the WER gain is not. Next: match the read text to the official
INCI names, then the app.

Matching to the official INCI names (threshold 90) raises the ingredient F1 of TrOCR from 0.549
to 0.581 on the 14 spare photos; about half of its replacements are right, so the app must show
them as suggestions.

## Git conventions

- One branch per task (`feat/...`, `data/...`, `docs/...`), merged into `main` through a pull request.
- [Conventional Commits](https://www.conventionalcommits.org/) messages.
- No data or model weights in Git.
