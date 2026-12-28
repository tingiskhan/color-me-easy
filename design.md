# Software Design Document: ColorMe Easy

**Photo-to-colouring-page service — vector output**

Status: v3 · Scope: single-user / personal deployment.

---

## 0. What changed from v2, and why

v2 specified a pure image-processing pipeline: quantise a photo into flat colour regions, draw
the boundaries between them, vectorise. That was built, tuned hard against real photographs, and
**found to have a ceiling it cannot cross**. v3 records what was learned and what replaced it.

| v2 | v3 | Reason |
| :--- | :--- | :--- |
| Region boundaries are the whole algorithm | Gemini redraws the photo; region tracing is the fallback | §3.1. A tracer draws where colour changes. It cannot know a mane is strands or that a blurred meadow is blades of grass, because that information is not in the pixels — it is knowledge about horses and grass. |
| Pillow + NumPy only (§3.4 open question) | OpenCV added, then demoted to the fallback path | The v2 doc asked to validate the Pillow-only bet against ~20 real photos. It failed: mottled regions, speckled foliage, contour-banded skies. OpenCV fixed those and the result was still not a colouring page. |
| `ModeFilter` for speckle | Connected-component pruning | A majority vote thins speckle without removing it — a dense field of specks wins its own majority. Working on components removes them outright, and is faster than the O(n·m²) filter v2 flagged as the likely bottleneck. |
| Stateless, nothing persisted | Postgres + S3-compatible object storage | Generated pages and the metadata describing them are kept. Source photographs are still never stored. |
| Module-level constants | `pydantic-settings` | Deployment overrides everything from the environment without code changes. |
| Single flat project | `uv` workspace: `backend/`, `storage/`, `frontend/` | Storage is a real package with its own dependencies, tests and migrations. |
| "Nothing is stored — images are processed in memory and discarded" | Notice reflects the live backend | The old sentence became false the moment photos started going to Google. See §6. |

**Since v3: the classical tracer is gone.** v3 kept the region tracer as a credential-free
fallback behind the image model. It was removed, with OpenCV and NumPy, so that every page is
AI-generated: a fallback that produces a visibly worse product was not worth carrying. When the
model cannot draw, the request now fails with a reason (§5). The v2/v3 rows above are history;
the rest of this document describes the code as it is.

Also resolved: **v2 §10 q1** ("is bilateral filtering required?") — the answer turned out to be
"neither option is sufficient". **v2 §10 q4** (PDF orientation) — implemented; potrace does not
auto-rotate, so the page size is chosen from the source aspect ratio.

---

## 1. System overview

```
Browser (single static HTML file)
        │  multipart POST /api/convert   (photo)      POST /api/generate   (description only)
        ▼
FastAPI ──► pipeline.convert()
              │
              └─► Gemini image model  ── redraws the photo as line art
                    └── few-shot harness: worked photo→page example pairs
        ──► pipeline.generate()
              │
              └─► Gemini image model  ── draws from the description
                        │
                        ▼  1-bit PBM
                   potrace ──► SVG or PDF
                        │
                        ▼
        Postgres (row) + S3 bucket (bytes)   — results only, never the source photo
```

One process, one container. Postgres and the bucket are external and both optional.

---

## 2. Tech stack

| Component | Choice | Notes |
| :--- | :--- | :--- |
| Language | Python 3.12 | |
| Workspace | `uv` workspace, lockfile committed | Members: `backend`, `storage` |
| API | FastAPI + Uvicorn | `python-multipart` for uploads |
| Line art | `google-genai` (Gemini image models) | The only backend |
| Imaging | Pillow | Decoding uploads, binarising the model's output |
| Vectorisation | `potrace` (system binary) | GPL — see §9 |
| Persistence | SQLAlchemy 2.0, Alembic, `psycopg`, `boto3` | Postgres + any S3-compatible bucket |
| Config | `pydantic-settings` | `COLORME_` env prefix |
| Frontend | One `frontend/index.html`, no build step | Served by FastAPI |

---

## 3. Producing line art

### 3.1 Why a tracer is not enough

This is the central finding of the project, and it cost several iterations to learn properly.

A colouring page needs **closed contours enclosing paintable regions**. Region tracing produces
exactly that, and does it well. What it cannot do is *decide what to draw*. Given a photograph of
a bay horse, the body is a smooth expanse of brown: there is no colour boundary at the muscle
lines, so nothing is drawn there and the horse comes out an empty silhouette.

Two fixes were tried and both helped without closing the gap:

* **Colour clustering in CIE-Lab before boundary extraction**, which stops a gradient sky from
  being sliced into contour bands. Thresholding *pairs* of palette entries does not work — a
  larger palette packs entries closer together, so a real boundary spanning several steps
  vanishes. Clustering the palette first is invariant to `k`. Complete linkage, not single, so
  clusters cannot chain across the whole palette one small step at a time.
* **XDoG on luminance**, which does recover the horse's face, mane and muscle lines — that
  structure is present as *shading* even where there is no colour change.

The combination was a recognisable, printable page. It was still visibly a traced photograph:
wobbly strokes, an arbitrary background, no invented detail. A reference colouring page instead
outlines clouds that are not cloud-shaped in the photo and draws grass as discrete blades. That
is redrawing from knowledge, and no filter chain gets there. The tracer was first demoted to a
fallback and then removed altogether.

### 3.2 The backend: Gemini (`app/generative.py`)

The photo, an instruction, and a few-shot harness go to a Gemini image model; a raster colouring
page comes back.

**The harness matters.** Instructions alone ("no shading, no filled black areas") are weaker than
showing finished work. Each request interleaves worked pairs before the real photo:

```
text   "Here are worked examples of the style required."
text   "Example 1 — input photograph:"                      image  <photo>
text   "Example 1 — the colouring page it should produce:"  image  <page>
…
text   "Now do the same for the photograph that follows."
image  <the upload>
```

Pairs live in `backend/app/style_examples/` as `<name>.source.<ext>` / `<name>.target.<ext>`.
`COLORME_GEMINI_MAX_EXAMPLES` caps how many are sent — each pair costs input tokens on *every*
request (two pairs ≈ 695 KB of base64).

`detail` and `thickness` are expressed in the prompt rather than applied as filters, because
"how much should a child have to colour in" is a statement about the drawing, not a kernel size.

**API constraints worth recording**, both learned by introspecting the installed SDK rather than
from documentation:

* `response_format.mime_type` accepts **only** `image/jpeg`. The input image type accepts PNG and
  others; the *output* type does not, and it is strictly enforced. Line art therefore returns
  JPEG-compressed, and hard black strokes on white are exactly what JPEG rings around — the dots
  that thresholds into are left to potrace's turdsize filter (§3.4).
* `aspect_ratio` is a fixed enumeration. The nearest supported ratio is chosen so the model does
  not crop or letterbox the subject on its own.

### 3.3 Around the model (`app/pipeline.py`)

What is left of the pipeline is the plumbing on either side of the model call:

1. **Decode & normalise** the upload — format allowlist, decompression-bomb guard, EXIF
   orientation, RGB, downscale to `target_px` (1800 final, 900 preview) — and re-encode it as
   PNG, so the model is sent exactly what the part is labelled as.
2. **Call the model** (§3.2). A failure here is the request's failure (§5).
3. **Binarise** the returned raster: threshold to a hard bilevel image, widening the strokes
   first at heavy `thickness`.
4. **Vectorise** (§3.4).

### 3.4 Vectorisation

potrace turns the 1-bit PBM into SVG or PDF:

* `-a 1.2` corner smoothing — reads as deliberate rather than machine-traced.
* `-t` turdsize, scaled with `detail` — the speckle filter, free.
* `-b pdfpage -P <size> -M 0.5in` — the entire PDF export path.

**potrace emits only the traced paths, so the SVG background is transparent.** On a dark page
that renders as black strokes on black. An opaque white rect is injected behind the paths: a
colouring page is ink on paper, and the paper should be real. PDFs already have a page and are
left alone.

### 3.5 Parameters

| API param | Range | Effect |
| :--- | :--- | :--- |
| `detail` | 1–10 | prompt guidance tier, turdsize |
| `thickness` | 1–5 | prompt guidance + `MinFilter` |

Presets: *Toddler* `(2, 4)` · *Kids* `(5, 3)` · *Advanced* `(9, 1)`.

---

## 4. API

### `POST /api/convert`

`multipart/form-data`: `file`, `format` (`svg`|`pdf`), `detail` (1–10), `thickness` (1–5),
`preview` (bool), `instructions` (free text, capped at `COLORME_MAX_INSTRUCTION_CHARS`).

`instructions` is appended to the prompt **last**, labelled as coming from the user, so it reads
as an amendment to the style brief rather than a replacement for it ("remove the text in the
background", "leave out the fence").

Responses: `200` · `400` malformed image or disallowed format · `403` cross-site · `413` over `MAX_UPLOAD_BYTES` ·
`422` out-of-range params, or the model refused · `500` potrace failure · `503` image model
unconfigured or unavailable. Errors from the model carry `X-Colorme-Failure-Reason` (§5).

### `POST /api/generate`

A page drawn from a description alone, with no photograph. `multipart/form-data`: `prompt`
(required, 1–500 characters, blank after trimming is a `422`), `orientation`
(`portrait`|`landscape`), and the same `format`, `detail`, `thickness` and `preview` as above.

A separate endpoint rather than an optional `file` on `/api/convert`, because the contracts
differ in two ways that an either/or field would hide:

* **The text is the subject, not an amendment.** It gets its own prompt
  (`TEXT_BASE_PROMPT`), sharing `STYLE_RULES` with the photo prompt so the two cannot drift on
  what a colouring page is. The few-shot harness sends the finished pages only — with nothing to
  redraw, the example photographs would be noise.
* **There is no source size.** `orientation` supplies the shape: `3:4` or `4:3` for the model,
  and the same pair picks the PDF page.

Responses: `200` · `422` bad prompt or parameters, or the model refused · `500` potrace failure ·
`503` image model unconfigured or unavailable. Errors carry `X-Colorme-Failure-Reason`.

**Known gap: no PDF of a described page from the UI.** A PDF is a second request, and for a
description that is a second, different drawing — not the one on screen. The page disables
Download PDF without a photo and points at Print. Closing this means vectorising one raster
twice in a single request (or keeping the raster), which the stateless design does not do yet.

### `GET /api/status`

`{"available", "model", "message", "storage": {"enabled", "bucket"}}`. The page probes this on
load so it can say *before* the user waits that nothing can be generated, and disable the button.

### `GET /api/pages` · `GET /api/pages/{id}/content`

The gallery. `/api/pages` returns recent rows as metadata; `/content` streams the bytes back
**through the API rather than handing out a presigned bucket URL**. Presigned URLs are
cross-origin, so the page cannot `fetch` them, which means a gallery tile cannot be printed or
re-downloaded — only right-click-saved. Proxying costs a hop and makes every tile a first-class
result. It also keeps bucket credentials and the bucket's hostname off the wire.

### `GET /healthz` · `GET /`

Health probe; static frontend. Startup shells `potrace --version` and refuses to boot without it,
and logs a warning if no image-model key is configured.

### The page (`frontend/index.html`)

One static file, no build step. The shape of it is a consequence of generation being slow and
metered:

* **Generation is explicit.** v2 debounced a `preview=true` call off every slider movement. At
  ~18 s and ~$0.045 a call that is indefensible, and it also meant a pasted photo was sent to
  Google before the user had a chance to say anything about it. Pasting now only stages the
  image; a single full-width **Create colouring page** button sends it. Changing a slider or the
  instructions marks the result stale rather than re-firing.
* **The photo is optional.** The controls are there from the start, and the one text box changes
  meaning with the mode: without a photo it is the description and is required (plus a
  portrait/landscape choice); with one it is the optional extra instructions. *Remove photo*
  goes back. When the server has no image model the page says up front that describing a picture
  is unavailable, rather than letting the request fail.
* **Controls are grouped by what they act on.** The controls panel is *what to make* — presets
  sitting directly above the sliders they set, then the instructions box, then the primary
  button at the bottom, in reading order. A separate toolbar is *what to do with the result*
  (view toggle, Print, Download SVG, Download PDF) and stays hidden until a result exists, so it
  is never a row of dead buttons. Putting the one action that costs money in among seven
  secondary buttons is how the first version got it wrong.
* **A real elapsed counter**, not a progress bar — nothing downstream reports progress.
* **The gallery** renders `/api/pages`, refreshed after every generation. Tiles are full results:
  clickable into the stage, printable, downloadable.
* **Printing** goes through a hidden iframe, so the page prints the drawing and not the app.
* **The privacy line is static** (§6): every page goes through the image model, so there is
  only one thing it can truthfully say. Blob URL ownership is tracked
  explicitly — opening a gallery tile used to revoke the in-flight result's URL.

### Concurrency — do not miss this

The endpoint is declared **`def`, not `async def`**, so Starlette runs it in the threadpool. The
pipeline blocks on a multi-second HTTP call to the model, which would stall the event loop for
every other request, health checks included.

---

## 5. Failure handling

The SDK exposes a typed exception hierarchy carrying HTTP status codes, so failures are
classified on status rather than by parsing message text. Each maps to a short reason code:

`not_configured` · `quota` · `auth` · `unavailable` · `timeout` · `refused` ·
`invalid_request` · `unknown`

**The provider's own error text names internal quota metrics and buckets.** It belongs in the
log, not in a response. The wire carries only the code; the page turns it into a sentence.

There is no fallback: nothing but the image model can draw a page. On both endpoints a failure
is the request's failure — `GenerationUnavailableError` carries the reason code, which becomes a
`503` (`422` for `refused`, which is about the request rather than the service) with the code in
`X-Colorme-Failure-Reason` and the matching sentence as the error detail. With no key configured
every request fails this way with `not_configured`, and the service logs a warning at startup.

---

## 6. Privacy — read this before changing the notice

The position changed twice and the user-facing copy must keep up.

* **Source photographs and typed descriptions are sent to Google**, always: the image model
  draws every page. That is a real disclosure and the page makes it.
* **Source photographs are never persisted.** Only facts *about* them — format, dimensions, byte
  size — are recorded. This is enforced structurally: no column in the schema can hold image
  bytes, and a test asserts it.
* **Generated pages are persisted** when storage is configured, along with the text typed for
  them (`instructions`) — for a described page, that is the description itself.

v2 claimed "nothing is stored — images are processed in memory and discarded". That sentence was
true when written and false afterwards. A privacy claim is a promise; when the architecture moves
under it, the claim is what has to change.

---

## 7. Persistence (`storage/`)

A workspace member, so it carries its own dependencies, tests and migrations.

### 7.1 Schema

One table, `coloring_pages`: what was asked for (`detail`, `thickness`, `output_format`), how it
was drawn (`backend`, `model`, `fallback_reason`, `duration_ms`), facts about the source, and
where the bytes live (`object_key`, `content_type`, `byte_size`).

A page drawn from a description has no source, so its `source_*` columns are null and its
description is in `instructions`; `source_format IS NULL` is how such a page is told apart.

`backend` and `fallback_reason` date from the tracer. New rows always record `gemini` and null;
the columns stay so that pages drawn by the tracer remain traceable to it.

### 7.2 Object storage

S3 API with an explicit `endpoint_url`, so RustFS, MinIO and AWS all work with configuration
alone. Keys are date-partitioned — `pages/YYYY/MM/DD/<uuid>.<ext>` — because a flat bucket stops
being navigable once pages accumulate.

### 7.3 Rules

* **Every generation is stored, previews included.** v3 originally stored only non-preview
  renders, on the v2 assumption that previews fire on every slider movement. That assumption died
  with debounced auto-conversion: generation is now explicit and every one of them costs ~$0.045,
  so discarding a preview throws away something the user paid for. There is no cheap render left
  to filter out.
* **A failed save never costs the user their page.** It is logged and swallowed.
* **A failed row write deletes the uploaded object**, or the bucket accumulates orphans that
  nothing references and nothing will collect.
* **Both halves are required.** A database with no bucket, or a bucket with no database, is not
  persistence; storage stays off until both are configured.

### 7.4 Configuration

All under the `COLORME_` prefix, with `GEMINI_API_KEY` read under its conventional name. See
`.env.example`. Two traps worth naming:

* The SQLAlchemy URL needs the `+psycopg` driver suffix.
* `COLORME_S3_FORCE_PATH_STYLE` defaults to true — self-hosted buckets rarely have DNS per
  bucket. Endpoint URLs are normalised on load, because pasting a full URL over a `https://HOST`
  placeholder yields `https://http://host`, which boto3 accepts and then cannot connect to.

---

## 8. Deployment

The `Dockerfile` is **written**, and CI publishes the image to GHCR. Deployment manifests live
outside this repository, with the cluster they describe. The notes from v2 all held: multi-stage
`uv` build, `apt-get install potrace`, non-root user, immutable tags, `limits.cpu: "2"` for the
decode and potrace bursts, and `livenessProbe.timeoutSeconds: 5` so a saturated threadpool does not
get the pod killed mid-request.

Three things v2 did not anticipate:

* **`readOnlyRootFilesystem: true` works — with an `emptyDir` at `/tmp`.** Nothing *durable*
  touches disk — Pillow on `BytesIO`, potrace on stdin/stdout, pages straight to the bucket — so
  no PVC is needed and the bucket stays the durable store. But Starlette spools a multipart upload
  past ~1 MB to a temp file, and uploads run to 15 MB: measured in the built image, a read-only
  root with no writable `/tmp` fails a 3 MB upload with "There was an error parsing the body"
  before the request ever reaches the pipeline. The `emptyDir` is what makes the read-only root
  hold.
* **Secrets**: the Gemini key, the database URL and the bucket credentials all belong in a
  secret store, never in committed configuration. `.env.example` is the template.
* **`proxy-read-timeout` must exceed generation time.** Full-resolution generation measures
  ~18 s; the ingress default will cut it off. `proxy-body-size` above `MAX_UPLOAD_BYTES` remains
  as essential as v2 said.

Two image-layout facts that are not obvious and will break the container if lost:

* **`uv sync` installs workspace members as editable by default.** That leaves `.pth` files
  pointing at `backend/` and `storage/`, which the runtime stage does not carry, so `import app`
  fails at startup. The build uses `uv sync --frozen --no-dev --no-editable`.
* **The repo layout is preserved under `/app` and `FRONTEND_DIR=/app/frontend` is set explicitly.**
  `alembic.ini` resolves `script_location` relative to the working directory, and `main.py` finds
  the frontend by walking up from its own file — a walk that lands nowhere useful once the package
  is installed into site-packages.

Migrations run as a **separate step before the rollout** (on Kubernetes, a Job), not an
initContainer: a bad migration should fail visibly once rather than crash-loop every pod, and it
should not re-run on every restart.

---

## 9. Licensing

The code is MIT. `THIRD_PARTY_NOTICES.md` is the full record; two points shaped the design:

* **potrace is GPL-2.0-or-later.** It is invoked as a separate binary, not linked. The published
  image contains it, so the build puts the matching source next to it.
* **Style examples must be CC0 or public domain.** The original pairs were of unverified provenance
  and were removed; `backend/app/style_examples/README.md` has the rules for adding new ones.

---

## 10. Measured behaviour

* **Generation**: ~18 s for a full-resolution page. This is why the UI shows a real elapsed
  counter rather than a fake progress bar.
* **Cost**: roughly $0.045 per image on `gemini-3.1-flash-image`. Image generation is
  **not available on the Gemini free tier** — the quota reports a limit of 0. Billing is required.
* **Tests**: 133 backend + 37 storage, 100 % branch coverage on both, enforced in the runner.
  The model is faked, so the suite says nothing about drawing quality — judge that on real
  photographs.

---

## 11. Open questions

1. **The prompt and harness are barely tuned.** They were written before a single real generation
   could be run, and have had one round of real output since. This is the highest-leverage thing
   left.
2. **Is one model the right one?** `gemini-3-pro-image` costs ~3–5× more. Untested against flash.
3. **Retention.** Pages accumulate with no expiry. A bucket lifecycle rule or a cleanup job will
   be wanted eventually, and the privacy notice should state how long pages are kept.
4. ~~**Is `detail` still meaningful on the generative path?**~~ **Answered: yes, both sliders
   are honoured.** Measured on the same photo: `detail=2` produced 11 paths / 30 KB of SVG,
   `detail=9` produced 157 paths / 84 KB; raising `thickness` moved ink coverage from 13.0 % to
   21.0 %. They stay.
5. **No rate limiting.** Each conversion costs real money now, which changes the calculus from
   v2's "nothing to abuse at personal scale".

---

## 12. Where to pick up

Roughly in order of value.

1. **Tune the prompt and the harness** (§11 q1). Still the highest-leverage thing left and still
   barely touched. The lever is `backend/app/generative.py::build_prompt` plus the pairs in
   `backend/app/style_examples/`. Judge changes on real photographs, not on synthetic ones —
   every quality regression in this project showed up only on real photos.
2. ~~**Replace the style examples** (§9).~~ **Done.** A cat and a horse pair, both from CC0 photos.
   Add or swap pairs with `scripts/make_style_example.py`; it overlaps with (1).
3. ~~**Write the `Dockerfile`** (§8).~~ **Done.** §8 records what was learned building it — the
   `/tmp` spool, `--no-editable`, and `FRONTEND_DIR`.
4. **Retention** (§11 q3). Pages accumulate with no expiry and the privacy notice says nothing
   about how long they are kept. A bucket lifecycle rule is probably the whole fix.
5. **Rate limiting** (§11 q5). Each conversion costs real money, so "nothing to abuse at personal
   scale" no longer holds.
6. **Try `gemini-3-pro-image`** (§11 q2). ~3–5× the cost, never compared against flash. Cheap
   experiment, easy to abandon.

**State of the repo**: `make check` is green with 100 % branch coverage on both members, and CI runs
it before building and publishing the image. An end-to-end conversion against a live Postgres and
S3 bucket has been verified to write a row plus an object whose bytes match what the API serves.

**Traps that have already bitten once**, so do not rediscover them:

* Run Alembic from the repo root (`-c storage/alembic.ini`). Running it from inside `storage/`
  makes pydantic-settings look for `storage/.env` and fail with `KeyError: 'url'`.
* Do not broaden `env_file` to pick up the root `.env` from the test suite. It holds the real
  Gemini key, and `make check` would then spend money on every run.
* `ruff format` reformats Python inside Markdown fences — hence `extend-exclude = ["*.md"]`. It
  also means a read-then-edit of a source file can go stale between the two steps.
