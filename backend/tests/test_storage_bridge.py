"""Persistence wiring: what the API records, and what it must never record."""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import ClassVar

import pytest

from app import storage as bridge
from app.generative import Options
from app.pipeline import Conversion
from colorme_storage import PageRecord, StorageSettings

from .conftest import photo

SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg>'


class RecordingRepository:
    """Captures what would have been written."""

    saved: ClassVar[list[PageRecord]] = []

    def __init__(self, settings: object, store: object | None = None) -> None:
        """Match the real constructor signature."""

    def save(self, record: PageRecord) -> None:
        """Record the call instead of touching Postgres or a bucket."""
        RecordingRepository.saved.append(record)


@pytest.fixture
def recording(monkeypatch: pytest.MonkeyPatch) -> type[RecordingRepository]:
    """Storage configured, with the repository swapped for a recorder."""
    RecordingRepository.saved = []
    configured = StorageSettings(database_url="sqlite://", s3_access_key_id="k", s3_secret_access_key="s")
    monkeypatch.setattr(bridge, "get_storage_settings", lambda: configured)
    monkeypatch.setattr(bridge, "Repository", RecordingRepository)
    return RecordingRepository


def a_conversion() -> Conversion:
    """A finished conversion."""
    return Conversion(data=SVG)


def test_nothing_is_written_when_storage_is_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default deployment keeps nothing and needs no database."""
    called: list[object] = []
    monkeypatch.setattr(bridge, "Repository", lambda *a, **k: called.append(a))
    unconfigured = StorageSettings()
    monkeypatch.setattr(bridge, "get_storage_settings", lambda: unconfigured)

    bridge.persist(photo(), a_conversion(), Options(), "image/svg+xml", 100)
    assert called == []


def test_the_generated_page_is_stored(recording: type[RecordingRepository]) -> None:
    """The deliverable is what gets kept."""
    bridge.persist(photo(), a_conversion(), Options(detail=7, thickness=2), "image/svg+xml", 4200)

    record = recording.saved[0]
    assert record.data == SVG
    assert record.output_format == "svg"
    assert record.detail == 7
    assert record.thickness == 2
    assert record.duration_ms == 4200


def test_the_source_photograph_is_not_stored(recording: type[RecordingRepository]) -> None:
    """Facts about the photo are recorded; the photo itself never leaves memory."""
    source = photo()
    bridge.persist(source, a_conversion(), Options(), "image/svg+xml", 100)

    record = recording.saved[0]
    assert record.source_format == "JPEG"
    assert record.source_width == 512
    assert record.source_byte_size == len(source)
    # The only bytes on the record are the generated page.
    assert record.data == SVG
    assert source not in record.data


def test_pdf_content_type_is_recorded(recording: type[RecordingRepository]) -> None:
    """Format is derived from the content type actually served."""
    bridge.persist(photo(), a_conversion(), Options(), "application/pdf", 100)
    assert recording.saved[0].output_format == "pdf"


def test_generated_pages_record_the_model(recording: type[RecordingRepository]) -> None:
    """Knowing which model drew a page matters once the model changes."""
    bridge.persist(photo(), a_conversion(), Options(), "image/svg+xml", 100)

    record = recording.saved[0]
    assert record.backend == "gemini"
    assert record.model is not None
    assert record.fallback_reason is None


def test_a_storage_failure_does_not_cost_the_user_their_page(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """They asked for a drawing, not for a database write."""
    configured = StorageSettings(database_url="sqlite://", s3_access_key_id="k", s3_secret_access_key="s")
    monkeypatch.setattr(bridge, "get_storage_settings", lambda: configured)

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("bucket on fire")

    monkeypatch.setattr(bridge, "Repository", explode)
    bridge.persist(photo(), a_conversion(), Options(), "image/svg+xml", 100)
    assert "could not persist" in caplog.text


def test_status_reports_whether_pages_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """/api/status tells the page whether anything is being retained."""
    unconfigured = StorageSettings()
    monkeypatch.setattr(bridge, "get_storage_settings", lambda: unconfigured)
    assert bridge.storage_status() == {"enabled": False, "bucket": None}

    configured = StorageSettings(
        database_url="sqlite://",
        s3_access_key_id="k",
        s3_secret_access_key="s",
        s3_bucket="pages",
    )
    monkeypatch.setattr(bridge, "get_storage_settings", lambda: configured)
    assert bridge.storage_status() == {"enabled": True, "bucket": "pages"}


class ListingRepository:
    """Returns canned pages and signed URLs."""

    def __init__(self, settings: object, store: object | None = None) -> None:
        """Match the real constructor signature."""

    def recent(self, limit: int = 50) -> list[SimpleNamespace]:
        """Two pages, newest first, as the real repository orders them."""
        return [
            SimpleNamespace(
                id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
                created_at=datetime(2026, 8, 27, 19, 9, tzinfo=UTC),
                output_format="svg",
                backend="gemini",
                detail=5,
                thickness=3,
                object_key="pages/2026/08/27/a.svg",
            ),
            SimpleNamespace(
                id=uuid.UUID("22222222-2222-2222-2222-222222222222"),
                created_at=datetime(2026, 8, 26, 10, 0, tzinfo=UTC),
                output_format="pdf",
                backend="classical",
                detail=2,
                thickness=4,
                object_key="pages/2026/08/26/b.pdf",
            ),
        ][:limit]

    def url_for(self, page: SimpleNamespace) -> str:
        """A signed link to the stored object."""
        return f"https://bucket.invalid/{page.object_key}?sig=x"


def test_no_gallery_without_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing is listed when nothing is kept."""
    unconfigured = StorageSettings()
    monkeypatch.setattr(bridge, "get_storage_settings", lambda: unconfigured)
    assert bridge.recent_pages() == []


def test_gallery_lists_pages_with_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each entry carries what the page needs to render a tile."""
    configured = StorageSettings(database_url="sqlite://", s3_access_key_id="k", s3_secret_access_key="s")
    monkeypatch.setattr(bridge, "get_storage_settings", lambda: configured)
    monkeypatch.setattr(bridge, "Repository", ListingRepository)

    listed = bridge.recent_pages()
    assert [p["format"] for p in listed] == ["svg", "pdf"]
    assert listed[0]["url"] == "/api/pages/11111111-1111-1111-1111-111111111111/content"
    assert listed[0]["created_at"].startswith("2026-08-27")


def test_gallery_respects_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A gallery must not load every page ever made."""
    configured = StorageSettings(database_url="sqlite://", s3_access_key_id="k", s3_secret_access_key="s")
    monkeypatch.setattr(bridge, "get_storage_settings", lambda: configured)
    monkeypatch.setattr(bridge, "Repository", ListingRepository)
    assert len(bridge.recent_pages(limit=1)) == 1


def test_a_broken_gallery_is_not_a_broken_service(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """If the bucket or database is down, converting must still work."""
    configured = StorageSettings(database_url="sqlite://", s3_access_key_id="k", s3_secret_access_key="s")
    monkeypatch.setattr(bridge, "get_storage_settings", lambda: configured)

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("bucket unreachable")

    monkeypatch.setattr(bridge, "Repository", explode)
    assert bridge.recent_pages() == []
    assert "could not list stored pages" in caplog.text


def test_previews_are_stored_too(recording: type[RecordingRepository]) -> None:
    """The model call is already paid for; discarding the result wastes the spend."""
    bridge.persist(photo(), a_conversion(), Options(preview=True), "image/svg+xml", 100)
    assert len(recording.saved) == 1


def test_instructions_are_recorded(recording: type[RecordingRepository]) -> None:
    """A page made with 'remove the fence' is not explicable from the sliders alone."""
    options = Options(instructions="remove the fence")
    bridge.persist(photo(), a_conversion(), options, "image/svg+xml", 100)
    assert recording.saved[0].instructions == "remove the fence"


def test_blank_instructions_are_stored_as_null(recording: type[RecordingRepository]) -> None:
    """An empty string in the column would be indistinguishable from 'the user typed nothing'."""
    bridge.persist(photo(), a_conversion(), Options(), "image/svg+xml", 100)
    assert recording.saved[0].instructions is None


def test_page_content_is_none_without_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing to serve when nothing is kept."""
    unconfigured = StorageSettings()
    monkeypatch.setattr(bridge, "get_storage_settings", lambda: unconfigured)
    assert bridge.page_content(uuid.uuid4()) is None


class ContentRepository(ListingRepository):
    """Serves bytes for a known id and nothing for anything else."""

    known = uuid.UUID("11111111-1111-1111-1111-111111111111")

    def get(self, page_id: uuid.UUID) -> SimpleNamespace | None:
        """Return the canned page only for the known id."""
        if page_id != self.known:
            return None
        return SimpleNamespace(object_key="pages/a.svg", content_type="image/svg+xml")

    def contents(self, page: SimpleNamespace) -> bytes:
        """The stored bytes."""
        return b"<svg/>"


def _configured(monkeypatch: pytest.MonkeyPatch, repository: Callable[..., object]) -> None:
    settings = StorageSettings(database_url="sqlite://", s3_access_key_id="k", s3_secret_access_key="s")
    monkeypatch.setattr(bridge, "get_storage_settings", lambda: settings)
    monkeypatch.setattr(bridge, "Repository", repository)


def test_page_content_returns_bytes_and_type(monkeypatch: pytest.MonkeyPatch) -> None:
    """Served through our own API, so the browser can print and re-download it."""
    _configured(monkeypatch, ContentRepository)
    assert bridge.page_content(ContentRepository.known) == (b"<svg/>", "image/svg+xml")


def test_unknown_page_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """An id that is not stored yields a 404 upstream."""
    _configured(monkeypatch, ContentRepository)
    assert bridge.page_content(uuid.uuid4()) is None


def test_a_bucket_failure_is_not_a_crash(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """An unreachable bucket becomes a 404, not a 500."""

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("bucket unreachable")

    _configured(monkeypatch, explode)
    assert bridge.page_content(uuid.uuid4()) is None
    assert "could not read stored page" in caplog.text


def test_gallery_urls_are_same_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Presigned links are cross-origin, so the page could not fetch or print them."""
    _configured(monkeypatch, ListingRepository)
    for page in bridge.recent_pages():
        assert page["url"].startswith("/api/pages/")


def test_a_described_page_has_no_source_facts(recording: type[RecordingRepository]) -> None:
    """Drawn from text: nothing to record about a photograph, and the prompt is the provenance."""
    bridge.persist(None, a_conversion(), Options(instructions="a dragon on a bicycle"), "image/svg+xml", 10)

    record = recording.saved[0]
    assert record.data == SVG
    assert record.instructions == "a dragon on a bicycle"
    assert record.source_format is None
    assert record.source_width is None
    assert record.source_byte_size is None
