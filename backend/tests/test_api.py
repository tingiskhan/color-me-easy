"""HTTP surface (§4) and the upload guards (§6)."""

import uuid

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings, settings
from app.generative import FailureReason
from app.pipeline import GenerationUnavailableError

from .conftest import FakeClient, encode, two_block_image


def _upload(
    name: str = "photo.png", data: bytes | None = None, mime: str = "image/png"
) -> dict[str, tuple[str, bytes, str]]:
    return {"file": (name, data if data is not None else encode(two_block_image(120, 120)), mime)}


def test_healthz(client: TestClient) -> None:
    """The probe endpoint the deployment leans on."""
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_index_is_served(client: TestClient) -> None:
    """The single-file frontend is served from the app itself."""
    res = client.get("/")
    assert res.status_code == 200
    assert "ColorMe Easy" in res.text


def test_index_is_revalidated_on_every_load(client: TestClient) -> None:
    """A deploy must reach the browser: a heuristically cached page hides whatever is new."""
    assert client.get("/").headers["cache-control"] == "no-cache"


@pytest.mark.parametrize(
    ("fmt", "media_type", "magic"),
    [("svg", "image/svg+xml", b"<svg"), ("pdf", "application/pdf", b"%PDF")],
)
def test_convert_returns_the_requested_format(
    client: TestClient, drawing_model: FakeClient, fmt: str, media_type: str, magic: bytes
) -> None:
    """Both deliverables come back with the right content type and payload."""
    res = client.post("/api/convert", files=_upload(), data={"format": fmt, "preview": "true"})
    assert res.status_code == 200
    assert res.headers["content-type"].startswith(media_type)
    assert magic in res.content[:512]


def test_download_sets_attachment_filename(client: TestClient, drawing_model: FakeClient) -> None:
    """Non-preview requests are downloads; preview requests are not."""
    res = client.post("/api/convert", files=_upload(), data={"preview": "false"})
    assert res.status_code == 200
    assert "coloring-page.svg" in res.headers["content-disposition"]

    preview = client.post("/api/convert", files=_upload(), data={"preview": "true"})
    assert "content-disposition" not in preview.headers


def test_oversized_upload_is_rejected(client: TestClient) -> None:
    """The cap is enforced while reading, not by trusting Content-Length."""
    oversized = b"\x00" * (settings.max_upload_bytes + 1024)
    res = client.post("/api/convert", files=_upload(data=oversized))
    assert res.status_code == 413


def test_empty_upload_is_rejected(client: TestClient) -> None:
    """A zero-byte body is a client error."""
    res = client.post("/api/convert", files=_upload(data=b""))
    assert res.status_code == 400


def test_garbage_body_is_a_client_error(client: TestClient) -> None:
    """Undecodable bytes map to 400, not 500."""
    res = client.post("/api/convert", files=_upload(data=b"definitely not an image"))
    assert res.status_code == 400


def test_disallowed_format_is_a_client_error(client: TestClient) -> None:
    """A real image in a format we do not accept still gets 400."""
    bmp = encode(two_block_image(40, 40), fmt="BMP")
    res = client.post("/api/convert", files=_upload("photo.bmp", bmp, "image/bmp"))
    assert res.status_code == 400


@pytest.mark.parametrize(
    "params",
    [
        {"detail": "99"},
        {"detail": "0"},
        {"thickness": "6"},
        {"thickness": "0"},
        {"format": "png"},
    ],
)
def test_out_of_range_params_are_rejected(client: TestClient, params: dict[str, str]) -> None:
    """Bounds live in the signature, so FastAPI answers 422 before any work happens."""
    res = client.post("/api/convert", files=_upload(), data={"preview": "true", **params})
    assert res.status_code == 422


def test_convert_is_unavailable_without_the_image_model(client: TestClient) -> None:
    """Nothing else can draw the page, so the client is told why instead."""
    res = client.post("/api/convert", files=_upload(), data={"preview": "true"})
    assert res.status_code == 503
    # Quota messages name internal metrics, so only a short code crosses the wire.
    assert res.headers["x-colorme-failure-reason"] == "not_configured"
    assert "API key" in res.json()["detail"]


def test_a_refused_photo_is_a_client_error(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """A refusal is about this photo, not about the service."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise GenerationUnavailableError(FailureReason.REFUSED)

    monkeypatch.setattr(main, "convert", refuse)
    res = client.post("/api/convert", files=_upload(), data={"preview": "true"})
    assert res.status_code == 422
    assert res.headers["x-colorme-failure-reason"] == "refused"


def test_status_reports_unavailable_when_unconfigured(client: TestClient) -> None:
    """The page asks up front, so it can warn before the user waits on a conversion."""
    body = client.get("/api/status").json()
    assert body["available"] is False
    assert body["model"] is None
    assert "API key" in body["message"]


def test_status_reports_the_model_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a key present there is nothing to warn about."""
    monkeypatch.setattr(main, "settings", Settings(gemini_api_key="test-key"))
    with TestClient(main.app) as configured_client:
        body = configured_client.get("/api/status").json()
    assert body["available"] is True
    assert body["model"] == Settings().gemini_model
    assert body["message"] is None


def test_pages_endpoint_is_empty_without_storage(client: TestClient) -> None:
    """The gallery is absent, not broken, when nothing is being kept."""
    res = client.get("/api/pages")
    assert res.status_code == 200
    assert res.json() == {"pages": []}


@pytest.mark.parametrize("limit", ["0", "101", "abc"])
def test_pages_limit_is_bounded(client: TestClient, limit: str) -> None:
    """An unbounded limit would let one request load the whole bucket."""
    assert client.get(f"/api/pages?limit={limit}").status_code == 422


def test_instructions_are_accepted(client: TestClient, drawing_model: FakeClient) -> None:
    """The free-text box posts alongside the sliders, and reaches the model."""
    res = client.post(
        "/api/convert",
        files=_upload(),
        data={"preview": "true", "instructions": "remove the background text"},
    )
    assert res.status_code == 200
    assert "remove the background text" in drawing_model.interactions.calls[0]["input"][0]["text"]


def test_overlong_instructions_are_rejected(client: TestClient) -> None:
    """The whole request is billed by input tokens; there is no reason for an essay."""
    res = client.post("/api/convert", files=_upload(), data={"preview": "true", "instructions": "x" * 501})
    assert res.status_code == 422


def test_unknown_page_content_is_404(client: TestClient) -> None:
    """Storage is off in tests, so every page id is unknown."""
    res = client.get(f"/api/pages/{uuid.uuid4()}/content")
    assert res.status_code == 404


def test_malformed_page_id_is_422(client: TestClient) -> None:
    """The path parameter is a UUID."""
    assert client.get("/api/pages/not-a-uuid/content").status_code == 422


def test_stored_page_is_served_with_its_content_type(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Serving stored pages same-origin is what lets the page print and re-download them."""
    monkeypatch.setattr(main, "page_content", lambda _id: (b"<svg/>", "image/svg+xml"))
    res = client.get(f"/api/pages/{uuid.uuid4()}/content")
    assert res.status_code == 200
    assert res.content == b"<svg/>"
    assert res.headers["content-type"].startswith("image/svg+xml")


@pytest.mark.parametrize(
    ("fmt", "media_type", "magic"),
    [("svg", "image/svg+xml", b"<svg"), ("pdf", "application/pdf", b"%PDF")],
)
def test_generate_draws_from_a_description(
    client: TestClient, drawing_model: FakeClient, fmt: str, media_type: str, magic: bytes
) -> None:
    """A description alone is enough: no upload anywhere in the request."""
    res = client.post("/api/generate", data={"prompt": "a dragon on a bicycle", "format": fmt})
    assert res.status_code == 200
    assert res.headers["content-type"].startswith(media_type)
    assert magic in res.content[:512]
    assert "x-colorme-failure-reason" not in res.headers
    assert res.headers["content-disposition"] == f'attachment; filename="coloring-page.{fmt}"'


def test_generate_sends_the_description_and_orientation(client: TestClient, drawing_model: FakeClient) -> None:
    """What the user typed and the shape they chose are what reach the model."""
    res = client.post(
        "/api/generate",
        data={"prompt": "  a dragon on a bicycle  ", "orientation": "landscape", "preview": "true"},
    )
    assert res.status_code == 200
    assert "content-disposition" not in res.headers
    call = drawing_model.interactions.calls[0]
    assert call["input"][0]["text"].endswith("Subject described by the user: a dragon on a bicycle")
    assert call["response_format"]["aspect_ratio"] == "4:3"


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"prompt": ""},
        {"prompt": "   "},
        {"prompt": "x" * 501},
        {"prompt": "a cat", "orientation": "diagonal"},
        {"prompt": "a cat", "detail": "11"},
    ],
)
def test_generate_rejects_bad_requests(client: TestClient, drawing_model: FakeClient, data: dict[str, str]) -> None:
    """Nothing is drawn, and nothing is paid for, without a usable description."""
    assert client.post("/api/generate", data=data).status_code == 422
    assert drawing_model.interactions.calls == []


def test_generate_is_unavailable_without_the_image_model(client: TestClient) -> None:
    """Without a key nothing can be drawn, so the client is told why instead."""
    res = client.post("/api/generate", data={"prompt": "a cat"})
    assert res.status_code == 503
    assert res.headers["x-colorme-failure-reason"] == "not_configured"
    assert "API key" in res.json()["detail"]


def test_a_refused_description_is_a_client_error(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """A refusal is about this prompt, not about the service."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise GenerationUnavailableError(FailureReason.REFUSED)

    monkeypatch.setattr(main, "generate", refuse)
    res = client.post("/api/generate", data={"prompt": "a cat"})
    assert res.status_code == 422
    assert res.headers["x-colorme-failure-reason"] == "refused"
