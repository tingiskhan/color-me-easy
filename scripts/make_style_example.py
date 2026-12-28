"""Add a few-shot style pair from a CC0 / public-domain photograph.

Copies the photo to `backend/app/style_examples/<name>.source.<ext>` and writes the matching
`<name>.target.png` by running it through the app's own Gemini pipeline, so every target is a
derivative of a source we are allowed to use. Record the photo in CREDITS.md alongside it.

    GEMINI_API_KEY=... uv run python scripts/make_style_example.py ~/Downloads/cat.jpg cat

The existing examples are deliberately not sent: a new target is drawn from the prompt and its
own photograph alone.
"""

import re
from io import BytesIO
from pathlib import Path
from typing import Annotated

import typer
from PIL import Image

from app.config import Settings
from app.generative import LineArtRequest, Options, to_line_art
from app.pipeline import _as_png, _decode

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "backend" / "app" / "style_examples"
# Lower case, digits and dashes: load_examples splits on ".source.", so no dots in the name.
NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]*")


def _valid_name(name: str) -> str:
    if not NAME_PATTERN.fullmatch(name):
        raise typer.BadParameter("use lower case letters, digits and dashes")
    return name


def _has_suffix(photo: Path) -> Path:
    if not photo.suffix:
        raise typer.BadParameter("the photo needs a file extension (.jpg, .png, ...)")
    return photo


def main(
    photo: Annotated[
        Path,
        typer.Argument(
            help="CC0 or public-domain source photograph.", exists=True, dir_okay=False, callback=_has_suffix
        ),
    ],
    name: Annotated[
        str, typer.Argument(help="Pair name, e.g. 'cat' (lower case, digits, dashes).", callback=_valid_name)
    ],
    *,
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing pair.")] = False,
) -> None:
    """Add a few-shot style pair from a CC0 / public-domain photograph."""
    settings = Settings(gemini_example_dir=None)
    if not settings.gemini_enabled:
        raise typer.BadParameter("not set", param_hint="GEMINI_API_KEY")

    source_out = EXAMPLES_DIR / f"{name}.source{photo.suffix.lower()}"
    target_out = EXAMPLES_DIR / f"{name}.target.png"
    existing = sorted(EXAMPLES_DIR.glob(f"{name}.source.*")) + sorted(EXAMPLES_DIR.glob(f"{name}.target.*"))
    if existing and not force:
        raise typer.BadParameter(f"already exists (use --force): {', '.join(map(str, existing))}", param_hint="NAME")

    # Read up front: with --force the photo may be the very source file about to be replaced.
    # Then the same decode, orientation and downscale as an upload, so the target matches what
    # the service would draw for this photo.
    data = photo.read_bytes()
    image = _decode(data, settings.target_px_final)
    request = LineArtRequest(size=image.size, options=Options())
    pbm = to_line_art(_as_png(image), request, settings)

    # Only once the model has succeeded, so a failed run leaves the old pair intact. A stale
    # half with another extension would otherwise be picked up instead of the new one.
    for path in existing:
        path.unlink()
    source_out.write_bytes(data)
    Image.open(BytesIO(pbm)).save(target_out, format="PNG")
    typer.echo(f"wrote {source_out}\nwrote {target_out}\nnow add a row for '{name}' to CREDITS.md")


if __name__ == "__main__":
    typer.run(main)
