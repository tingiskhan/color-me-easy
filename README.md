# ColorMe Easy

Turn a photograph — or just a description — into a printable colouring page: vector SVG or a
print-ready PDF.

Upload a photo, or type what you want drawn, pick how much detail and how thick the lines should
be, and get back clean black line art on white paper. A single static page drives it; a FastAPI
service does the work.

## Why a filter chain is not enough

The first version of this project was a pure image-processing pipeline: quantise the photo into
flat colour regions, draw the boundaries between them, vectorise. It was tuned hard against real
photographs and it has a ceiling it cannot cross.

A tracer draws where colour changes. It cannot know that a mane is strands of hair, or that a
blurred meadow is blades of grass, because that is not in the pixels — it is knowledge about
horses and grass. Given a bay horse, the body is a smooth expanse of brown, so nothing is drawn
there and the horse comes out an empty silhouette.

So an image model **redraws** the photo as line art, and the tracer has been removed: every page
is AI-generated. `design.md` is the full record of what was tried and why.

## How it works

```
Browser (frontend/index.html)
        │  multipart POST /api/convert   (photo)      POST /api/generate   (description only)
        ▼
FastAPI ──► pipeline.convert()
              └─► Gemini image model  — redraws the photo, with a few-shot style harness
        ──► pipeline.generate()
              └─► Gemini image model  — draws from the description
                        ▼  1-bit PBM
                   potrace ──► SVG or PDF
                        ▼
        Postgres (row) + S3 bucket (bytes)   — results only, never the source photo
```

* **Generative backend** — the photo, an instruction and any worked photo→page example pairs go to
  a Gemini image model. Showing finished work beats describing it, so pairs in
  `backend/app/style_examples/` do much of the styling; with none there, the instruction is sent
  alone. Pairs come only from CC0 / public-domain photos — see that directory's README.
* **No fallback** — the image model is the only thing that draws. Without an API key, or when a
  model call fails, the request fails: the response carries `X-Colorme-Failure-Reason` and the
  page says why. The test suite fakes the model, so it still runs offline and free.
* **Vectorisation** — `potrace` turns the bilevel image into paths. SVG output gets an opaque white
  rectangle injected behind the paths, because potrace emits only the traced paths and a
  transparent background renders as black-on-black in a dark viewer.
* **Persistence** — optional and all-or-nothing: with a database *and* a bucket configured, every
  generated page is stored and shows up in the gallery. Source photographs never are.

## Quickstart

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), and the `potrace` binary — the service
checks for it at startup and refuses to boot without it.

```bash
sudo apt-get install potrace     # or: brew install potrace
uv sync                          # or: make install
cp .env.example .env             # set GEMINI_API_KEY; the rest is optional
make run                         # http://127.0.0.1:8000
```

`GEMINI_API_KEY` is the one value that matters: without it the service boots and serves the page
but cannot generate anything. The database and bucket are optional — without them nothing is kept.

```bash
make check      # ruff, ty and both test suites, 100 % branch coverage enforced
make migrate    # apply migrations (needs COLORME_DATABASE_URL)
make image      # build the container image locally
```

The workspace has two Python members: `backend/` (package `app` — API, pipeline, Gemini client)
and `storage/` (package `colorme_storage` — models, migrations, bucket). `frontend/index.html` is
one file with no build step.

Docstrings follow the Google style, and `make check` enforces it. A docstring longer than one line
needs `Returns:`, `Yields:` and `Raises:` sections where they apply. Tests are exempt from the sections.

## Configuration

Everything is read from the environment. Settings use the `COLORME_` prefix; the Gemini key is read
under its conventional name. Nothing is required to boot — each unset value falls back to a default,
and an unconfigured subsystem simply stays off — but without `GEMINI_API_KEY` no page can be drawn.

| Variable | Default | What it does |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | — | Credentials for the image model. Unset means nothing can be generated. |
| `COLORME_GEMINI_MODEL` | `gemini-3.1-flash-image` | Image model to call. |
| `COLORME_GEMINI_IMAGE_SIZE` | `2K` | Output size for a full render (`1K` for previews). |
| `COLORME_GEMINI_MAX_EXAMPLES` | `2` | Style pairs sent per request. Each one is billed as input tokens on *every* call. |
| `COLORME_GEMINI_TIMEOUT_SECONDS` | `90` | Per-request timeout to the model. |
| `COLORME_MAX_UPLOAD_BYTES` | `15728640` | Upload cap. The request body is counted as it arrives and cut off just above this. |
| `COLORME_MAX_INSTRUCTION_CHARS` | `500` | Cap on the free-text instructions field. |
| `COLORME_DATABASE_URL` | — | SQLAlchemy URL. **Needs the `+psycopg` suffix.** |
| `COLORME_DATABASE_POOL_SIZE` | `5` | Connection pool size. |
| `COLORME_S3_ENDPOINT_URL` | — | Bucket endpoint. Any S3-compatible store (RustFS, MinIO, AWS). |
| `COLORME_S3_BUCKET` | `colorme-pages` | Bucket name. |
| `COLORME_S3_REGION` | `us-east-1` | Region, required by the S3 API even when meaningless. |
| `COLORME_S3_ACCESS_KEY_ID` / `_SECRET_ACCESS_KEY` | — | Bucket credentials. Both must be set for storage to switch on. |
| `COLORME_S3_FORCE_PATH_STYLE` | `true` | Path-style addressing; self-hosted buckets rarely have DNS per bucket. |
| `COLORME_S3_PREFIX` | `pages` | Key prefix. Keys are date-partitioned: `pages/YYYY/MM/DD/<uuid>.<ext>`. |
| `FRONTEND_DIR` | repo `frontend/` | Where `index.html` lives. The container sets it explicitly. |

The remaining knobs (binarisation threshold, potrace and PDF page settings) are overridable the same
way — see `backend/app/config.py` for the full list.

Three things that have caught people out:

* **The `+psycopg` suffix.** `postgresql://…` will not resolve a driver;
  `postgresql+psycopg://…` will.
* **Endpoint URLs are normalised on load.** Pasting a full URL over the `https://HOST` placeholder
  yields `https://http://host`, which boto3 accepts and then cannot connect to. Repeated schemes
  are collapsed and a bare host defaults to `http`.
* **Run Alembic from the repo root** (`alembic -c storage/alembic.ini upgrade head`, or
  `make migrate`). From inside `storage/` it looks for `storage/.env` and fails with
  `KeyError: 'url'`.

**Storage needs both halves.** A database with no bucket, or a bucket with no database, is not
persistence — it stays off until both are configured. `GET /api/status` reports which it is.

## API

### `POST /api/convert`

`multipart/form-data`:

| Field | Type | Default |
| :--- | :--- | :--- |
| `file` | the photograph (JPEG, PNG or WebP) | required |
| `format` | `svg` \| `pdf` | `svg` |
| `detail` | 1–10 | `5` |
| `thickness` | 1–5 | `3` |
| `preview` | bool — smaller and faster | `false` |
| `instructions` | free text, e.g. "leave out the fence" | `""` |

`instructions` is appended to the prompt last, labelled as coming from the user, so it reads as an
amendment to the style brief rather than a replacement for it.

Responses: `200` · `400` malformed image or disallowed format · `403` sent by another site's page · `413` over the upload cap ·
`422` out-of-range parameters, or the model refused the photo · `500` potrace failure ·
`503` the image model is unconfigured or unavailable.

When the model does not draw the page, one header says why:

| Header | Value |
| :--- | :--- |
| `X-Colorme-Failure-Reason` | `not_configured`, `quota`, `auth`, `unavailable`, `timeout`, `refused`, `invalid_request`, `unknown` |

The provider's own error text names internal quota metrics and buckets, so it goes to the log, not
onto the wire. The page turns the code into a sentence.

### `POST /api/generate`

Draws a page from a description alone — no photograph. `multipart/form-data`:

| Field | Type | Default |
| :--- | :--- | :--- |
| `prompt` | what to draw, e.g. "a dragon riding a bicycle" (1–500 characters) | required |
| `orientation` | `portrait` \| `landscape` | `portrait` |
| `format` | `svg` \| `pdf` | `svg` |
| `detail` | 1–10 | `5` |
| `thickness` | 1–5 | `3` |
| `preview` | bool — smaller and faster | `false` |

With no photograph there is no size to inherit, so `orientation` picks the aspect ratio and the
PDF page. Here the text is the subject itself, not an amendment, and it gets its own prompt; the
style examples are sent as finished pages only.

As on `/api/convert`, when the image model is unconfigured or fails, the request fails and
`X-Colorme-Failure-Reason` says why.

Responses: `200` · `422` blank or overlong prompt, out-of-range parameters, or the model refused
the description · `500` potrace failure · `503` the image model is unconfigured or unavailable.

Each call is a fresh drawing, so asking again with `format=pdf` returns a *different* picture from
the SVG before it. The page therefore offers Print, not Download PDF, for described pages.

### Other endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/status` | Whether the image model is available, which model, and whether storage is on. The page probes this on load so it can warn before the user waits on a conversion. |
| `GET /api/pages?limit=N` | Recent pages as metadata, for the gallery. |
| `GET /api/pages/{id}/content` | Streams a stored page back **through the API**, not as a presigned bucket URL — a cross-origin URL cannot be fetched by the page, which would make a gallery tile unprintable. |
| `GET /healthz` | Liveness/readiness probe. |
| `GET /` | The frontend. |

## Deployment

One process, one container. Postgres and the bucket are external and both optional. CI publishes
the image to the GitHub Container Registry:

| Tag | Published on |
| :--- | :--- |
| `ghcr.io/tingiskhan/color-me-easy:<version>` | a `v<version>` git tag, e.g. `v0.1.1` → `0.1.1` |
| `ghcr.io/tingiskhan/color-me-easy:<short sha>` | every push to `master` |

There is no `:latest`: with it, a restart can silently change what is running.

```bash
docker run --rm -p 8000:8000 --read-only --tmpfs /tmp --env-file .env \
  ghcr.io/tingiskhan/color-me-easy:0.1.1
```

**There is no authentication and no rate limiting, and every conversion is billed to your Gemini
key.** Keep it on a trusted network or put a sign-in in front of it.

With a database configured, apply migrations before starting a release that carries new ones. Run
them as a separate step rather than on container start, so a bad migration fails once and visibly:

```bash
docker run --rm --env-file .env ghcr.io/tingiskhan/color-me-easy:0.1.1 \
  alembic -c storage/alembic.ini upgrade head
```

What is worth knowing on any platform (§8 of `design.md` has the reasoning):

* **A proxy in front must wait longer than generation takes.** A full-resolution page takes ~18 s,
  so allow 120 s. Set its body-size limit above `COLORME_MAX_UPLOAD_BYTES` (20 MB is enough), so
  a too-large upload is refused by the application rather than by the proxy.
* **The root filesystem can be read-only, but `/tmp` must be writable.** Nothing durable touches
  disk, but uploads past ~1 MB are spooled to a temp file and fail to parse without it.
* **A proxy must pass the original `Host` header on.** Requests made by other sites' pages are
  refused, and over plain HTTP that is decided by comparing `Origin` with `Host`.
* **It runs as uid 10001** and needs no capabilities.
* **`GET /healthz` is the probe**, with a timeout of about 5 s: a conversion occupies a threadpool
  worker for ~18 s, and a 1 s timeout under load gets the container killed mid-request.
* **One worker, around 2 CPUs and 2 GiB of memory.** Decoding and potrace are short CPU bursts;
  concurrency comes from Starlette's threadpool.

The container keeps the repo layout under `/app`, because `storage/alembic.ini` resolves its script
location relative to the working directory, and it sets `FRONTEND_DIR=/app/frontend`, because the
installed package cannot find the frontend by walking up from its own file.

## Privacy

* **Source photographs and descriptions are sent to Google** when the image model is in use. The
  page discloses this, driven by `/api/status`, so the notice always matches what the server
  actually does.
* **Source photographs are never persisted.** Only facts *about* them — format, dimensions, byte
  size. This is structural: no column in the schema can hold image bytes, and a test asserts it.
* **Generated pages are persisted** when storage is configured, and there is currently no expiry.
  So is the text typed alongside them — instructions for a photo, or the description a page was
  drawn from.

## Licensing

The code in this repository is released under the [MIT licence](LICENSE).

Third-party components keep their own licences; [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
lists them. The ones worth knowing about:

* **potrace is GPL-2.0-or-later.** The backend runs it as a separate binary rather than linking
  it, and it is not part of the source release. The container image does include it, with the
  matching source in `/usr/share/doc/potrace/source`. Keep that if you redistribute the image.
* **Pages are generated by Google's Gemini API**, under Google's terms. Source photos, prompts and
  the style examples are sent to Google on every conversion.
* **Style examples** under `backend/app/style_examples/` must be CC0 or public domain, with their
  sources credited in `backend/app/style_examples/CREDITS.md`.
