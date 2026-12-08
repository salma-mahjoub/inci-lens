# inci-lens

Read the ingredient list on a hair product from a photo, and show the official function of each
ingredient.

> **Status:** work in progress. Project setup stage; no model has been trained yet.

## Research question

Do realistic synthetic data (blur, glare, curvature) improve text recognition on real cosmetic
labels?

## Planned pipeline

1. **Quality check:** reject blurry or dark photos.
2. **Detection:** locate the ingredient list.
3. **Line segmentation:** split the list into text lines.
4. **Recognition:** read each line (OCR).
5. **Matching:** map words to official INCI names, or mark them as unknown.
6. **Result:** show functions and EU regulatory status from CosIng.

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

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md).
