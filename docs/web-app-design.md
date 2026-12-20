# Web app (PWA), version 1: design

Status: proposed, 2026-12-20. Target release: 1.1.0.

## Intent

Someone has just bought a **hair product** (shampoo, conditioner, mask, treatment) and wants to
understand what is in it. They open the app, take a photo of the ingredient list on the back of
the bottle, or pick an image, and get a short, plain answer: which ingredients were recognised and
what each one is for.

The app is the friendly face of the models already published in 1.0.0. It must feel simple and
modern, work the same on a phone and in a desktop browser, and be installable. The project's goal
is to show professional work, so quality, honesty about limits and a clean repository matter as
much as the screens.

## Goals

- Photo (camera or file) to answer in a few taps, no account, no setup.
- Clear that it is **for hair products**, in the copy and the examples.
- French and English, with a visible choice; the phone's language is the default.
- Light and dark modes that follow the phone; one calm identity based on `#5e1941`, not girly,
  fine for anyone.
- Installable on the home screen (PWA); the shell works offline, the analysis needs the network.
- Honest: say what was recognised, flag that reading can be wrong, never claim an ingredient is
  good or bad, never invent a name.
- Deployed on Vercel from the same repository, with tests and CI like the rest of the project.

## Non-goals (version 1)

Accounts, history of past scans, barcode lookup or a product database, a "good or bad" score,
allergen alerts, comparing products, sharing, a better reader (that is 2.0.0), native apps, other
product types than hair care (the models were trained on hair products; other cosmetics may work
but are not promised).

## Anti-goals

- A health or safety verdict. A function says what an ingredient can do, nothing more.
- A pink, "beauty-app" look. A heavy dashboard feel.
- Storing user photos anywhere, or keeping any secret in the browser.
- Showing misread text as if it were an ingredient.

## Users and flow

One person, on their phone in a shop or at home, in French or English.

```
Home ──(take / choose photo)──> Analysing ──> Result ──(new photo)──> Home
                                   │
                                   └──> Error (no list found | service busy | offline | other)
```

**Home.** Logo, language switch (FR | EN), headline "Understand what is in your hair product",
one line saying to photograph the ingredient list (INCI) on the back of a shampoo, conditioner,
mask or treatment, two buttons ("Take a photo", "Choose an image"), and a small note: indicative
analysis, check the label.

**Analysing.** The photo with a calm progress state naming the steps ("Finding the list",
"Reading", "Matching names"). Steps are presentational: the service answers in one call. If the
service is waking up, say so ("Waking up the service, this can take a minute").

**Result.** The photo with the list outlined, a count ("27 ingredients recognised"), one card per
ingredient in label order (name, then its roles as short phrases), a quiet note when some items
could not be recognised, a "Show what was read" disclosure with the raw text, the source line
(CosIng, European Commission) and the limits note, and "New photo".

**Errors.** Each has its own plain message and a way out: no list found (tips: back of the
product, closer, good light, try again), service busy (the free service is shared; try again in a
few minutes), offline, unexpected problem.

## Constraints

- **Free hosting.** The models run on the existing free ZeroGPU Space; Vercel serves only the app.
- **Shared GPU quota.** Calls with no signed-in visitor are billed to the Space's shared
  anonymous allowance (Gradio documentation, "ZeroGPU quota exceeded: Space app has reached its
  GPU limit"). When it is used up, every visitor gets the "service busy" error until it resets.
  Acceptable for a version 1 and a portfolio demo; it is the main reason to keep the service
  address configurable. A signed-in Hugging Face quota is not an option for a consumer app.
- **Cold starts.** The Space sleeps after inactivity; the first call can take minutes.
- **The Space returns text today.** A structured response is needed (see Service contract).
- **Privacy.** The photo is sent to the Space, processed in memory and not kept by our code. The
  app says so in an "About" sheet.
- **Browser support:** current Safari (iOS), Chrome (Android and desktop), Firefox, Edge.

## Approaches considered

1. **The app calls the Space directly (chosen).** Through the official Gradio JavaScript client.
   Free, no relay, no secret to hide because the Space is public. Cost: shared quota (above) and
   the app depends on the Space being up.
2. **A relay on Vercel between the app and the Space.** Can hide the Space address and add
   rate limiting. More code and one more thing to run, with no gain while the Space is public and
   the quota is shared anyway.
3. **Our own backend on a paid server.** Dependable speed, no shared quota. Costs money and
   operations work; right for a later version if usage justifies it.

Because the service address is a setting, moving from 1 to 3 later changes configuration and one
module, not the screens.

Stack choice (a call, not a user decision): **Vite + React + TypeScript + vite-plugin-pwa**, plain
CSS with design tokens (no UI kit), npm, Node LTS. Next.js would add a server and complexity the
app does not need; a plain static single-page app deploys to Vercel as is.

## Architecture

Two repositories, one job each:

```
inci-lens/                 models, reading chain, the Space (this repository, public)
  deploy/huggingface/      the Space (adds the structured /analyze endpoint)
  src/inci_lens/           Python package (adds the payload builder)

inci-lens-app/             the PWA (separate repository, private until release; Vercel root)
  src/                     components, i18n, theme, service client, image utils
  public/                  icons, manifest assets
  vercel.json              security headers
```

The app only knows the Space through the service contract below, so the two evolve independently.
Once the app is released, the app repository goes public and this repository links to it.

### Service contract (Space side)

A new endpoint `/analyze` next to the existing page (Gradio Blocks wrapping the current
interface, endpoint added with `gr.api`), decorated for ZeroGPU like `run`. It takes the photo and
returns plain JSON built by a pure, tested function `to_payload(analysis)` in the Python package:

```json
{
  "schema_version": 1,
  "found": true,
  "score": 0.99,
  "box": {"xmin": 0.2, "ymin": 0.3, "xmax": 0.7, "ymax": 0.8},
  "ingredients": [
    {"name": "GLYCERIN",
     "roles": [{"en": "attracts and holds water (moisturising)",
                "fr": "attire et retient l'eau (hydratant)"}]}
  ],
  "no_function": ["CAPRYLOYL GLYCERIN"],
  "unrecognised": 3,
  "text": "AQUA, SODIUM LAURETH SULFATE, ..."
}
```

Both languages are returned, so switching language never repeats the analysis. When no list is
found: `found: false` and empty lists. The existing `/run` endpoint and page stay unchanged.

### App side

- **Service client:** one module wrapping `@gradio/client` (`Client.connect(spaceId)`, then
  `predict("/analyze", …)` with the photo as a file reference). It validates the response shape,
  maps failures to typed errors (no list, busy, offline, other) and is the only code that knows
  about Gradio.
- **Photo handling:** a camera input (`capture`) and a gallery input; before sending, the photo is
  corrected for EXIF orientation and downscaled to at most 1600 px on the long side as JPEG, to
  speed up the upload on mobile.
- **State:** one small state machine (home, analysing, result, error); the result is pushed to the
  browser history so Back returns home.
- **i18n:** a typed dictionary for FR and EN; initial language from `navigator.language`
  (French if it starts with `fr`, English otherwise), saved in local storage; `<html lang>` follows.
- **Theme:** CSS custom properties; `prefers-color-scheme` switches light and dark; `theme-color`
  meta for both. Tokens (from the approved mockups): brand `#5e1941`; light: background `#fbf9fa`,
  surface `#ffffff`, text `#1f1a1d`, muted `#6b6168`, border `#eadfe6`, chip `#f1e6ee`; dark:
  background `#150d12`, surface `#21151c`, border `#33222b`, accent `#e6bfd4`, primary button
  `#7d2658`. Contrast: brand on light about 12:1, white on the dark-mode button about 9:1.
- **Logo and icons:** the approved "viewfinder" mark (a pump bottle framed like in a camera,
  with a hair wave on the label) as SVG source; favicon, apple-touch icon, 192/512 px and
  maskable icons generated from it at build time.
- **PWA:** web manifest (name, short name, icons, theme and background colours, standalone),
  service worker generated by vite-plugin-pwa caching the app shell with an update prompt; API
  calls are never cached.
- **Configuration:** `VITE_SPACE_ID` (default `salma-mahjoub/inci-lens-demo`).

### Deployment

Vercel project connected to the app repository; production from `main`, preview per pull request.
`vercel.json` sets security headers including a content security policy that allows the Space
origin (`*.hf.space`) for connections. Default Vercel domain for now (a call).

## Quality bar

- **Tests:** unit tests for i18n, language detection, image resizing, response validation and
  error mapping; component tests for the four screens with a fake service; one end-to-end smoke
  test with a mocked service. Python tests for `to_payload`.
- **CI:** in the app repository, a job (install, lint, type-check, test, build) on every pull request, like the Python project.
- **Accessibility:** semantic structure, labelled controls, visible focus, touch targets of at
  least 44 px, reduced-motion respected, text contrast as above, language attribute set.
- **Lighthouse on the built home page:** PWA installable; accessibility 95 or more; performance
  90 or more on a mobile profile.
- **Honesty:** the limits note and the "check the label" line are always visible on the result;
  nothing is worded as a health claim.

## Success looks like

The app can be installed on a phone and used on desktop; a photo of the back of a hair product
gives the answer in French or English; limits and errors are explained, never hidden; the CI is
green; the release notes and README present it as 1.1.0 with a screenshot.

## Choices made without asking (to be checked)

Stack (Vite, React, TypeScript), npm, plain CSS tokens, default Vercel domain, history entry for
the result, camera and gallery buttons both shown on desktop (the camera button then opens the
file chooser), 1600 px upload size, both languages returned by the service, copy wording in
French and English, Lighthouse thresholds.

## Open items for the implementation plan

Exact French and English strings; the progress wording; the About sheet text; the icon
generation tool (`@vite-pwa/assets-generator` is the candidate); how the Space's second endpoint
is tested locally without a GPU; whether to pin the Gradio client to the Space's Gradio version.
