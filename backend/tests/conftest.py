"""Shared fixtures. Every image is synthesised in memory; no fixture files on disk."""

import base64
from collections.abc import Iterator
from functools import partial
from io import BytesIO
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app import main, pipeline
from app.config import Settings
from app.main import app


def encode(img: Image.Image, fmt: str = "PNG", **kwargs: Any) -> bytes:
    """Serialise a Pillow image to bytes."""
    buf = BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def two_block_image(width: int = 200, height: int = 200) -> Image.Image:
    """A hard vertical seam: red left half, blue right half."""
    img = Image.new("RGB", (width, height), (40, 40, 200))
    img.paste((200, 40, 40), (0, 0, width // 2, height))
    return img


def photo() -> bytes:
    """A stand-in for an uploaded photograph: a JPEG, wider than tall."""
    return encode(two_block_image(512, 487), fmt="JPEG")


def decode_pbm(pbm: bytes) -> Image.Image:
    """Open the PBM as a mode-1 image, where a pixel value of 0 is a black line."""
    img = Image.open(BytesIO(pbm))
    assert img.mode == "1"
    return img


def ink(pbm: bytes) -> int:
    """How many pixels of the PBM are black."""
    return decode_pbm(pbm).histogram()[0]


def line_art_png(width: int = 64, height: int = 64) -> bytes:
    """A plausible model response: black strokes on white, with anti-aliased edges."""
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)
    draw.rectangle((5, 20, width - 6, 23), fill=0)
    draw.rectangle((5, 24, width - 6, 25), fill=90)  # the grey fringe a real model returns
    return encode(img)


class FakeInteractions:
    """Records the request and replays a canned response."""

    def __init__(self, response: object | Exception) -> None:
        """Store the canned response (or the error to raise)."""
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> object:
        """Stand in for the SDK call, recording what was sent."""
        self.calls.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class FakeClient:
    """Stands in for `genai.Client`."""

    def __init__(self, response: object | Exception) -> None:
        """Answer every call with `response`, or raise it."""
        self.interactions = FakeInteractions(response)


def fake_client(image: bytes | None = None, error: Exception | None = None) -> FakeClient:
    """A client whose interactions.create returns `image`, or raises `error`."""
    if error is not None:
        return FakeClient(error)
    data = base64.standard_b64encode(image).decode("ascii") if image is not None else ""
    output = SimpleNamespace(data=data) if image is not None else None
    return FakeClient(SimpleNamespace(output_image=output))


@pytest.fixture
def two_block_png() -> bytes:
    """PNG bytes of the two-block seam image."""
    return encode(two_block_image())


@pytest.fixture
def landscape_png() -> bytes:
    """A wider-than-tall two-block image."""
    return encode(two_block_image(300, 150))


@pytest.fixture
def client() -> Iterator[TestClient]:
    """TestClient with the app's lifespan running, so the potrace check is exercised."""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def drawing_model(monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    """The image model configured and faked, so both endpoints run end to end offline."""
    model = fake_client(line_art_png())
    monkeypatch.setattr(pipeline, "settings", Settings(gemini_api_key="test-key"))
    monkeypatch.setattr(main, "convert", partial(pipeline.convert, client=model))
    monkeypatch.setattr(main, "generate", partial(pipeline.generate, client=model))
    return model
