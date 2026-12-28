"""Upload guards on the way in and the potrace call on the way out."""

import re
from io import BytesIO

import pytest
from PIL import Image, ImageFile

from app import pipeline
from app.config import settings
from app.generative import Options
from app.pipeline import PipelineError, VectorizeError, _decode, convert, vectorize

from .conftest import FakeClient, encode, two_block_image


def test_exif_orientation_is_applied() -> None:
    """A landscape frame tagged 'rotate 90' comes out portrait."""
    exif = Image.Exif()
    exif[274] = 6  # Orientation: rotate 90 CW
    data = encode(two_block_image(120, 60), fmt="JPEG", exif=exif)

    width, height = _decode(data, 400).size
    assert height > width


def test_exif_orientation_survives_downscaling() -> None:
    """The photo is shrunk before it is rotated, which must not lose the orientation tag."""
    exif = Image.Exif()
    exif[274] = 6
    assert _decode(encode(two_block_image(1200, 600), fmt="JPEG", exif=exif), 400).size == (200, 400)


def test_palette_image_becomes_rgb() -> None:
    """Palette pixels are indices, so they are converted before being resampled."""
    img = _decode(encode(two_block_image(1200, 600).convert("P")), 400)
    assert (img.mode, img.size) == ("RGB", (400, 200))


def test_undecodable_input_raises_pipeline_error() -> None:
    """Garbage bytes are a client error, not a crash."""
    with pytest.raises(PipelineError):
        _decode(b"this is not an image", 400)


@pytest.mark.parametrize("fmt", ["BMP", "GIF", "JPEG2000", "TIFF"])
def test_other_formats_never_reach_their_decoder(monkeypatch: pytest.MonkeyPatch, fmt: str) -> None:
    """Rejecting a format after decoding it would still expose its decoder to the upload."""
    data = encode(two_block_image(40, 40), fmt=fmt)

    def fail(self: ImageFile.ImageFile) -> None:
        pytest.fail(f"{self.format} was decoded")

    monkeypatch.setattr(ImageFile.ImageFile, "load", fail)
    with pytest.raises(PipelineError, match="not a JPEG, PNG or WebP"):
        _decode(data, 400)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_accepted_formats_are_decoded(fmt: str) -> None:
    """Every format the page offers gets through the allowlist."""
    assert _decode(encode(two_block_image(40, 20), fmt=fmt), 400).size == (40, 20)


def test_truncated_image_raises_pipeline_error() -> None:
    """A recognised format with a broken body is still a client error."""
    with pytest.raises(PipelineError, match="could not decode"):
        _decode(encode(two_block_image(400, 400), fmt="JPEG")[:-200], 400)


def test_pixel_limit_is_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pillow only warns between one and two times its limit, so the limit is checked here too."""
    monkeypatch.setattr(pipeline, "settings", settings.model_copy(update={"max_image_pixels": 100}))
    assert _decode(encode(two_block_image(10, 10)), 400).size == (10, 10)
    with pytest.raises(PipelineError, match="too many pixels"):
        _decode(encode(two_block_image(11, 10)), 400)


def test_iphone_mpo_is_accepted() -> None:
    """Apple writes HDR/portrait shots as multi-frame MPO; the first frame is a plain JPEG."""
    img = two_block_image(120, 60)
    data = encode(img, fmt="MPO", save_all=True, append_images=[img])
    assert Image.open(BytesIO(data)).format == "MPO", "fixture is not really an MPO"

    assert _decode(data, 400).size == (120, 60)


def test_decompression_bomb_guard(monkeypatch: pytest.MonkeyPatch, two_block_png: bytes) -> None:
    """Pillow's bomb error surfaces as PipelineError rather than escaping."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 16)
    with pytest.raises(PipelineError):
        _decode(two_block_png, 400)


def test_preview_downscales_further() -> None:
    """The model is sent at most 900 px for a preview and 1800 px for a download."""
    big = encode(two_block_image(2400, 2400))
    assert max(_decode(big, 900).size) == 900
    assert max(_decode(big, 1800).size) == 1800


def test_svg_output_is_svg(two_block_png: bytes, drawing_model: FakeClient) -> None:
    """End-to-end through the real potrace binary."""
    out = convert(two_block_png, fmt="svg", options=Options(detail=5, thickness=2, preview=True), client=drawing_model)
    assert b"<svg" in out.data[:512]


def test_pdf_output_is_pdf(two_block_png: bytes, drawing_model: FakeClient) -> None:
    """The PDF deliverable comes straight from potrace's pdfpage backend."""
    out = convert(two_block_png, fmt="pdf", options=Options(detail=5, thickness=2, preview=True), client=drawing_model)
    assert out.data.startswith(b"%PDF")


def _media_box(pdf: bytes) -> tuple[float, float]:
    match = re.search(rb"/MediaBox\s*\[\s*[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)", pdf)
    assert match, "no /MediaBox in potrace output"
    return float(match.group(1)), float(match.group(2))


def test_pdf_page_follows_source_orientation(
    two_block_png: bytes, landscape_png: bytes, drawing_model: FakeClient
) -> None:
    """Potrace does not auto-rotate, so we pick the page dimensions from the photo's shape."""
    portrait = convert(two_block_png, fmt="pdf", options=Options(preview=True), client=drawing_model)
    portrait_w, portrait_h = _media_box(portrait.data)
    assert portrait_h > portrait_w

    landscape = convert(landscape_png, fmt="pdf", options=Options(preview=True), client=drawing_model)
    landscape_w, landscape_h = _media_box(landscape.data)
    assert landscape_w > landscape_h


def test_vectorize_reports_potrace_failure() -> None:
    """A malformed bitmap surfaces as VectorizeError, which the API maps to 500."""
    with pytest.raises(VectorizeError):
        vectorize(b"not a bitmap", fmt="svg", detail=5, size=(10, 10))


def test_svg_gets_opaque_white_paper(two_block_png: bytes, drawing_model: FakeClient) -> None:
    """Potrace emits transparent SVG; on a dark page that is black strokes on black."""
    svg = convert(two_block_png, fmt="svg", options=Options(preview=True), client=drawing_model).data
    assert b'<rect width="100%" height="100%" fill="#ffffff"/>' in svg
    # It must sit behind the traced paths, not on top of them.
    assert svg.index(b"<rect") < svg.index(b"<path")


def test_pdf_is_left_alone(two_block_png: bytes, drawing_model: FakeClient) -> None:
    """The PDF backend already draws on a page; injecting SVG markup would corrupt it."""
    pdf = convert(two_block_png, fmt="pdf", options=Options(preview=True), client=drawing_model).data
    assert b"<rect" not in pdf
