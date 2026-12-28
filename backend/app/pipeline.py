"""Photo or description -> line art drawn by the image model -> vector.

The image model does the drawing; this module guards the upload on the way in and turns the
model's raster into the SVG and PDF deliverables on the way out.

Nothing is written to disk — Pillow works in memory, potrace on stdin/stdout.
"""

import logging
import re
import subprocess
import threading
from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import settings
from app.generative import (
    FailureReason,
    GenerationError,
    ImageClient,
    LineArtRequest,
    Options,
)
from app.generative import to_line_art as generate_line_art

logger = logging.getLogger(__name__)

Image.MAX_IMAGE_PIXELS = settings.max_image_pixels

# One full-size photo at a time: a decoded frame can take ~0.2 GB, and requests run in a threadpool
# of 40. Decoding is short next to the model call, so waiting here costs little.
_decode_lock = threading.Lock()


class PipelineError(Exception):
    """Bad input: undecodable, too many pixels, or otherwise unusable. Maps to HTTP 400."""


class VectorizeError(Exception):
    """potrace failed or timed out. Maps to HTTP 500."""


class GenerationUnavailableError(Exception):
    """The image model could not draw the page, and nothing else can.

    There is no second way to produce line art, so a model failure is the request's failure.
    """

    def __init__(self, reason: FailureReason) -> None:
        """Carry the client-safe reason code; the provider's own text stays in the log."""
        super().__init__(reason.value)
        self.reason = reason


def _turdsize(detail: int) -> int:
    """Speckle threshold for potrace: drops the dots JPEG ringing leaves around the strokes."""
    return max(2, 40 - detail * 3)


def _decode(data: bytes, target_px: int) -> Image.Image:
    """Decode, orient and downscale, with every hostile-input guard applied."""
    with _decode_lock:
        try:
            # `formats` keeps every other decoder away from the upload.
            img = Image.open(BytesIO(data), formats=sorted(settings.allowed_formats))
            # Pillow itself only warns up to twice its limit. Checked on the header, before decoding.
            if img.width * img.height > settings.max_image_pixels:
                raise PipelineError("image has too many pixels")
            img.load()
        except Image.DecompressionBombError as exc:
            raise PipelineError("image has too many pixels") from exc
        except UnidentifiedImageError as exc:
            raise PipelineError("not a JPEG, PNG or WebP image") from exc
        except (OSError, SyntaxError, ValueError) as exc:  # Pillow reports a broken PNG as SyntaxError
            raise PipelineError("could not decode image") from exc
        return _shrink_and_orient(img, target_px)


def _shrink_and_orient(img: Image.Image, target_px: int) -> Image.Image:
    """Fit within `target_px`, apply the EXIF rotation and flatten to RGB."""
    # Shrink first: rotating or converting makes a copy, which is costly at full size. Palette and
    # other modes that cannot be resampled smoothly have to be converted up front.
    if img.mode not in {"RGB", "L"}:
        img = img.convert("RGB")
    # Downscaling is what makes stroke width consistent across input resolutions.
    scale = target_px / max(img.size)
    if scale < 1:
        img = img.resize(
            (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return ImageOps.exif_transpose(img).convert("RGB")


def _as_png(img: Image.Image) -> bytes:
    """Re-encode a decoded frame as PNG, for callers that must hand off real image bytes."""
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# potrace emits only the traced paths, so the SVG background is transparent. On a dark page
# that renders as black strokes on black. A colouring page is ink on paper: make the paper real.
_SVG_OPEN_TAG = re.compile(rb"<svg\b[^>]*>")
_WHITE_PAPER = b'<rect width="100%" height="100%" fill="#ffffff"/>'


def _add_white_background(svg: bytes) -> bytes:
    """Insert an opaque white rect behind the traced paths."""
    match = _SVG_OPEN_TAG.search(svg)
    if match is None:  # pragma: no cover - potrace always emits an <svg> element
        return svg
    return svg[: match.end()] + _WHITE_PAPER + svg[match.end() :]


def vectorize(pbm: bytes, fmt: str, detail: int, size: tuple[int, int]) -> bytes:
    """Trace the bitmap with potrace. `size` only decides PDF page orientation."""
    args = [
        "potrace",
        "-",
        "-o",
        "-",
        "-a",
        settings.potrace_alphamax,
        "-O",
        settings.potrace_opttolerance,
        "-t",
        str(_turdsize(detail)),
    ]
    if fmt == "svg":
        args += ["-b", "svg"]
    else:
        width, height = size
        page = settings.pdf_page_landscape if width > height else settings.pdf_page_portrait
        args += ["-b", "pdfpage", "-P", page, "-M", settings.pdf_margin]

    try:
        proc = subprocess.run(  # noqa: S603 - fixed arguments and our own settings, never user input
            args,
            input=pbm,
            capture_output=True,
            timeout=settings.potrace_timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise VectorizeError("potrace timed out") from exc
    except FileNotFoundError as exc:
        raise VectorizeError("potrace binary not found") from exc

    if proc.returncode != 0:
        raise VectorizeError(f"potrace failed: {proc.stderr.decode(errors='replace')}")
    return _add_white_background(proc.stdout) if fmt == "svg" else proc.stdout


@dataclass(frozen=True)
class Conversion:
    """A finished SVG or PDF."""

    data: bytes


def _draw(png: bytes | None, size: tuple[int, int], options: Options, client: ImageClient | None) -> bytes:
    """Ask the image model for 1-bit PBM line art, from `png` or from the description alone."""
    if not settings.gemini_enabled:
        raise GenerationUnavailableError(FailureReason.NOT_CONFIGURED)
    try:
        return generate_line_art(png, LineArtRequest(size, options), settings, client)
    except GenerationError as exc:
        # The provider's own message names internal quota metrics, so it goes to the log; the
        # caller gets exc.reason, which is safe to show a user.
        logger.warning("image model failed (%s)", exc.reason.value, exc_info=True)
        raise GenerationUnavailableError(exc.reason) from exc


# With no photograph there is no size to inherit, so the caller picks a page shape. These snap
# to aspect ratios the API supports, and `vectorize` reads the same pair for PDF orientation.
ORIENTATION_SIZES: dict[str, tuple[int, int]] = {"portrait": (3, 4), "landscape": (4, 3)}


def generate(
    options: Options,
    orientation: str = "portrait",
    fmt: str = "svg",
    client: ImageClient | None = None,
) -> Conversion:
    """Draw a colouring page from `options.instructions` alone, with no source photograph."""
    size = ORIENTATION_SIZES[orientation]
    pbm = _draw(None, size, options, client)
    return Conversion(vectorize(pbm, fmt, options.detail, size))


def convert(
    data: bytes, fmt: str = "svg", options: Options | None = None, client: ImageClient | None = None
) -> Conversion:
    """Convert encoded image bytes into SVG or PDF colouring-page output."""
    options = options or Options()
    target_px = settings.target_px_preview if options.preview else settings.target_px_final
    # Send the decoded frame, not the upload: the bytes are then genuinely the PNG they are
    # labelled as (an iPhone MPO is neither PNG nor single-frame), EXIF rotation is already
    # baked in, and the payload is capped at target_px.
    img = _decode(data, target_px)
    pbm = _draw(_as_png(img), img.size, options, client)
    return Conversion(vectorize(pbm, fmt, options.detail, img.size))
