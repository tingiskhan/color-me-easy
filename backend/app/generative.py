"""Gemini image backend: draw colouring-page line art, from a photograph or from a description.

This is the only path that draws. Producing a mane as strands and a field as blades needs a
model that knows what a horse and grass are.

The output is a raster; potrace still turns it into the SVG and PDF deliverables.
"""

import base64
import mimetypes
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol

from google import genai
from PIL import Image, ImageFilter, ImageOps

from app.config import Settings

# Above this, outlines are drawn heavy; at or below FINE_STROKE_MAX, delicate.
HEAVY_STROKE_MIN = 4
FINE_STROKE_MAX = 2


class Interactions(Protocol):
    """The one SDK call this module makes."""

    def create(self, *args: Any, **kwargs: Any) -> object:
        """Ask the model for an interaction."""


class ImageClient(Protocol):
    """The part of `genai.Client` used here, so tests can stand in for it."""

    @property
    def interactions(self) -> Interactions:
        """The interactions API."""


@dataclass(frozen=True)
class Options:
    """What the caller asked for."""

    detail: int = 5
    thickness: int = 3
    preview: bool = False
    # Free text from the user, e.g. "remove the text in the background".
    instructions: str = ""


@dataclass(frozen=True)
class LineArtRequest:
    """One conversion, after the source image has been decoded and sized.

    Without a source image, `size` is only a shape: it picks the aspect ratio and, later, the
    PDF page orientation.
    """

    size: tuple[int, int]
    options: Options


# Aspect ratios the API accepts. The nearest one is picked so the model does not letterbox or
# crop the subject on its own.
SUPPORTED_ASPECT_RATIOS: tuple[tuple[str, float], ...] = (
    ("1:8", 0.125),
    ("1:4", 0.25),
    ("9:16", 0.5625),
    ("2:3", 0.667),
    ("3:4", 0.75),
    ("4:5", 0.8),
    ("1:1", 1.0),
    ("5:4", 1.25),
    ("4:3", 1.333),
    ("3:2", 1.5),
    ("16:9", 1.778),
    ("21:9", 2.333),
    ("4:1", 4.0),
    ("8:1", 8.0),
)

# What a colouring page is, whatever it is a picture of. Shared by both prompts so the two
# paths cannot drift apart on the rules that matter most.
STYLE_RULES = (
    "Draw confident, smooth, closed black outlines on a pure white background. "
    "Absolutely no shading, no grey, no hatching, no cross-hatching, no stippling and no "
    "filled black areas: every enclosed region must be left white so a child can colour it in. "
    "Dark fur, dark hair and shadows become outlined shapes, never solid black."
)

BASE_PROMPT = (
    "Redraw this photograph as a clean black-and-white colouring book page. "
    f"{STYLE_RULES} "
    "Keep the main subject clearly recognisable and correctly proportioned. "
    "Simplify the background into a few clean, deliberate shapes rather than copying its "
    "texture. Draw the whole scene; do not crop the subject."
)

# No photograph to redraw: the user's description is the whole brief, so there is nothing to
# stay faithful to and the composition is the model's to choose.
TEXT_BASE_PROMPT = (
    "Draw a clean black-and-white colouring book page of the subject described below. "
    f"{STYLE_RULES} "
    "Make the main subject large, centred and immediately recognisable. "
    "Keep any background to a few clean, deliberate shapes. Fill the page; do not crop the "
    "subject, and do not add any text, captions or borders."
)

# `detail` chooses how much a child is expected to colour, which is a statement about the
# drawing rather than a filter parameter, so it belongs in the prompt.
DETAIL_PROMPTS: tuple[tuple[int, str], ...] = (
    (
        3,
        (
            "Make it very simple, for a toddler: a small number of large, bold shapes with thick "
            "outlines and generous open areas. Omit small details entirely."
        ),
    ),
    (
        7,
        (
            "Use a moderate level of detail, for a young child: clear interior lines for the main "
            "features, but keep the shapes large enough to colour easily."
        ),
    ),
    (
        11,
        (
            "Use fine detail, for an older child or an adult: include interior linework such as "
            "individual strands of hair or fur, textured foliage and small background elements."
        ),
    ),
)


@dataclass(frozen=True)
class Example:
    """One worked example: a photograph and the colouring page it should have produced."""

    source: bytes
    source_mime: str
    target: bytes
    target_mime: str


def _mime_for(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "image/png"


@lru_cache(maxsize=4)
def load_examples(directory: Path | None, limit: int) -> tuple[Example, ...]:
    """Read `<name>.source.<ext>` / `<name>.target.<ext>` pairs, sorted by name and capped.

    Cached: the files never change at runtime and re-reading them per request is pure waste.
    A pair missing its other half is skipped rather than raising - a half-configured examples
    directory should degrade to a weaker prompt, not take the service down.

    Args:
        directory: Where the pairs live. None, or a path that is not a directory, means no examples.
        limit: The most pairs to return.

    Returns:
        The complete pairs, in name order.
    """
    if directory is None or not directory.is_dir():
        return ()

    examples: list[Example] = []
    for source in sorted(directory.glob("*.source.*")):
        name = source.name.split(".source.")[0]
        targets = sorted(directory.glob(f"{name}.target.*"))
        if not targets:
            continue
        target = targets[0]
        examples.append(
            Example(
                source=source.read_bytes(),
                source_mime=_mime_for(source),
                target=target.read_bytes(),
                target_mime=_mime_for(target),
            )
        )
        if len(examples) >= limit:
            break
    return tuple(examples)


def _image_part(data: bytes, mime_type: str) -> dict[str, str]:
    return {
        "type": "image",
        "data": base64.standard_b64encode(data).decode("ascii"),
        "mime_type": mime_type,
    }


def _style_parts(examples: tuple[Example, ...]) -> list[dict[str, str]]:
    """Finished pages only: with no photograph to redraw, the example photos would be noise."""
    parts: list[dict[str, str]] = [{"type": "text", "text": "Here are examples of the style required."}]
    for index, example in enumerate(examples, start=1):
        parts.append({"type": "text", "text": f"Example {index} - a finished colouring page:"})
        parts.append(_image_part(example.target, example.target_mime))
    parts.append({"type": "text", "text": "Now draw the requested subject in the same style."})
    return parts


def _example_parts(examples: tuple[Example, ...], *, from_photo: bool = True) -> list[dict[str, str]]:
    """Interleave each pair as photo -> finished page, so the style is shown, not just described."""
    if not examples:
        return []
    if not from_photo:
        return _style_parts(examples)
    parts: list[dict[str, str]] = [{"type": "text", "text": "Here are worked examples of the style required."}]
    for index, example in enumerate(examples, start=1):
        parts.append({"type": "text", "text": f"Example {index} - input photograph:"})
        parts.append(_image_part(example.source, example.source_mime))
        parts.append({"type": "text", "text": f"Example {index} - the colouring page it should produce:"})
        parts.append(_image_part(example.target, example.target_mime))
    parts.append({"type": "text", "text": "Now do the same for the photograph that follows."})
    return parts


class FailureReason(StrEnum):
    """Why the image model did not serve a request, as a short code safe to send to clients.

    The provider's own error text names internal metrics and quota buckets, so it belongs in
    the log, not in a response. The client gets a code it can turn into a useful sentence.
    """

    NOT_CONFIGURED = "not_configured"
    QUOTA = "quota"
    AUTH = "auth"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    REFUSED = "refused"
    INVALID_REQUEST = "invalid_request"
    UNKNOWN = "unknown"


# Explanations the UI shows. Phrased as what the operator should do about it.
FAILURE_MESSAGES: dict[FailureReason, str] = {
    FailureReason.NOT_CONFIGURED: "No image-model API key is configured on the server.",
    FailureReason.QUOTA: (
        "The image model's quota is exhausted. Image generation is not available on the "
        "Gemini free tier, so this usually means billing is not enabled."
    ),
    FailureReason.AUTH: "The image-model API key was rejected.",
    FailureReason.UNAVAILABLE: "The image model is temporarily unavailable.",
    FailureReason.TIMEOUT: "The image model took too long to respond.",
    FailureReason.REFUSED: "The image model declined to draw this.",
    FailureReason.INVALID_REQUEST: "The image model rejected the request.",
    FailureReason.UNKNOWN: "The image model could not be reached.",
}

# HTTP status -> reason. Anything unlisted falls through to UNKNOWN.
_STATUS_REASONS: dict[int, FailureReason] = {
    400: FailureReason.INVALID_REQUEST,
    401: FailureReason.AUTH,
    403: FailureReason.AUTH,
    404: FailureReason.INVALID_REQUEST,
    422: FailureReason.INVALID_REQUEST,
    429: FailureReason.QUOTA,
    500: FailureReason.UNAVAILABLE,
    502: FailureReason.UNAVAILABLE,
    503: FailureReason.UNAVAILABLE,
    504: FailureReason.TIMEOUT,
}


def classify(exc: Exception) -> FailureReason:
    """Map an SDK exception to a reason code, on status where the SDK gives us one."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status in _STATUS_REASONS:
        return _STATUS_REASONS[status]
    if isinstance(exc, TimeoutError):
        return FailureReason.TIMEOUT
    if isinstance(exc, ConnectionError):
        return FailureReason.UNAVAILABLE
    return FailureReason.UNKNOWN


class GenerationError(Exception):
    """The image model failed, refused, or returned nothing usable."""

    def __init__(self, message: str, reason: FailureReason = FailureReason.UNKNOWN) -> None:
        """Carry a client-safe reason code alongside the log-facing message."""
        super().__init__(message)
        self.reason = reason


def _aspect_ratio(size: tuple[int, int]) -> str:
    """Nearest supported aspect ratio to the source image."""
    width, height = size
    ratio = width / height
    return min(SUPPORTED_ASPECT_RATIOS, key=lambda pair: abs(pair[1] - ratio))[0]


def build_prompt(options: Options, *, from_photo: bool = True) -> str:
    """Full instruction for one conversion, or for one drawing made from a description alone."""
    guidance = next(text for threshold, text in DETAIL_PROMPTS if options.detail < threshold)
    if options.thickness >= HEAVY_STROKE_MIN:
        weight = "Use thick, heavy outlines."
    elif options.thickness <= FINE_STROKE_MAX:
        weight = "Use fine, delicate outlines."
    else:
        weight = "Use medium-weight outlines."
    extra = options.instructions.strip()
    if not from_photo:
        # Here the free text is the subject itself rather than an amendment to a photograph.
        return f"{TEXT_BASE_PROMPT} {guidance} {weight} Subject described by the user: {extra}"
    prompt = f"{BASE_PROMPT} {guidance} {weight}"
    if extra:
        # Last, so it can override the general guidance above where the two disagree, and
        # labelled so the model treats it as a request rather than as part of the style spec.
        prompt = f"{prompt} Additional instructions from the user: {extra}"
    return prompt


def _binarize(raw: bytes, settings: Settings, thickness: int) -> Image.Image:
    """Anti-aliased, JPEG-ringed greys to a hard bilevel image, which is what potrace traces."""
    img = Image.open(BytesIO(raw))
    img.load()
    grey = ImageOps.grayscale(img)
    # Thicken before thresholding: MinFilter spreads the dark pixels.
    if thickness >= HEAVY_STROKE_MIN:
        grey = grey.filter(ImageFilter.MinFilter(3))

    # potrace traces black as foreground. The dots that ringing thresholds into are left for
    # its own speckle filter.
    threshold = settings.gemini_binarize_threshold
    return grey.point(lambda value: 0 if value < threshold else 255).convert("1", dither=Image.Dither.NONE)


def to_line_art(
    data: bytes | None,
    request: LineArtRequest,
    settings: Settings,
    client: ImageClient | None = None,
) -> bytes:
    """Have the image model draw black line art on white.

    Args:
        data: The photograph to redraw, as PNG. None means there is no photograph and the drawing
            comes from `request.options.instructions` alone.
        request: The page size and what the caller asked for.
        settings: Credentials, model and rendering settings.
        client: Used instead of a real Gemini client when given.

    Returns:
        The drawing as 1-bit PBM bytes, ready for potrace.

    Raises:
        GenerationError: The model is not configured, failed, or returned no image.
    """
    if settings.gemini_api_key is None:  # pragma: no cover - guarded by the caller
        raise GenerationError("no Gemini API key configured")

    if client is None:
        client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())

    image_size = settings.gemini_preview_image_size if request.options.preview else settings.gemini_image_size
    from_photo = data is not None
    examples = load_examples(settings.gemini_example_dir, settings.gemini_max_examples)

    try:
        interaction = client.interactions.create(
            model=settings.gemini_model,
            input=[
                {"type": "text", "text": build_prompt(request.options, from_photo=from_photo)},
                *_example_parts(examples, from_photo=from_photo),
                *([_image_part(data, "image/png")] if data is not None else []),
            ],
            response_format={
                "type": "image",
                "image_size": image_size,
                "aspect_ratio": _aspect_ratio(request.size),
                "mime_type": settings.gemini_output_mime,
            },
            timeout=settings.gemini_timeout_seconds,
        )
    except Exception as exc:  # the SDK raises a wide range of transport and API errors
        raise GenerationError(f"image model request failed: {exc}", classify(exc)) from exc

    output = getattr(interaction, "output_image", None)
    if output is None or not output.data:
        raise GenerationError("image model returned no image", FailureReason.REFUSED)

    bilevel = _binarize(base64.standard_b64decode(output.data), settings, request.options.thickness)
    buffer = BytesIO()
    bilevel.save(buffer, format="PPM")  # mode "1" serialises as PBM (P4)
    return buffer.getvalue()
