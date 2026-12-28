# Style examples (few-shot harness)

Each pair is `<name>.source.<ext>` (a photograph) and `<name>.target.png` (the colouring page
that photograph should produce). They are sent to the image model ahead of the real upload, so
the style is *shown* rather than only described — showing a finished page with no filled black
areas works better than instructing "no shading".

**The directory may be empty.** With no pairs, few-shot is simply off and the request carries the
instruction alone; the service and the test suite both work that way. Tests never read this
directory's images — they synthesise their own pairs.

## Rules

1. **Sources are CC0 or public domain only.** No CC BY, no CC BY-SA, no "free to use" stock-site
   licences, no images of unknown origin. Check the licence on the file's own page (for
   Wikimedia Commons, the *Licensing* section must say CC0 or public domain), and prefer photos
   marked "own work" by the uploader over re-uploads from elsewhere.
2. **Targets are generated, never collected.** Every `*.target.png` must come from
   `scripts/make_style_example.py` run on its own source, so it is a derivative of a photo we are
   allowed to use and nothing else.
3. **Every pair has a row in [CREDITS.md](CREDITS.md)** — added in the same commit as the files.

These files are sent to Google on every request and shape every page produced, so a pair whose
provenance is not recorded does not belong here.

## Adding a pair

```sh
# 1. Download the photo yourself (a ~1–2 MP version is plenty; each source is re-sent as input
#    tokens on every request, so a 7 MB original is waste).
# 2. Generate the pair with the app's own pipeline:
GEMINI_API_KEY=... uv run python scripts/make_style_example.py ~/Downloads/cat.jpg cat
# 3. Look at cat.target.png. If it has filled black areas or is otherwise off-style, rerun with
#    --force (the model is not deterministic) or pick another photo.
# 4. Add a row to CREDITS.md and commit all three files together.
```

The script copies the photo to `<name>.source.<ext>` and writes `<name>.target.png`: the photo is
decoded and downscaled exactly as an upload would be, drawn by Gemini with the default options,
and binarised. Existing pairs are **not** sent while generating, so a new target depends only on
its own source. Names are lower case letters, digits and dashes.

## Configuration

Order is alphabetical by name; `COLORME_GEMINI_MAX_EXAMPLES` caps how many are sent (each pair
costs input tokens on every request). Point `COLORME_GEMINI_EXAMPLE_DIR` elsewhere to use a
different set.
