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

- Source of ingredient functions for the application (the glossary lists names only).
- Repository licence, to settle before going public. Ultralytics YOLO is AGPL-3.0: serving it in
  a public app means offering the app's source under the same licence. Plan: use Ultralytics for
  the experiment, keep the detector behind an interface, and decide on the numbers. If torchvision
  Faster R-CNN (BSD) is close, ship it and keep a permissive licence; if YOLO is clearly better,
  ship it and publish the repository under AGPL-3.0.

## Git conventions

- One branch per task (`feat/...`, `data/...`, `docs/...`), merged into `main` through a pull request.
- [Conventional Commits](https://www.conventionalcommits.org/) messages.
- No data or model weights in Git.
