"""Models, object storage and the repository that ties them together."""

import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from colorme_storage import PageRecord, Repository, StorageSettings, get_storage_settings
from colorme_storage.database import StorageNotConfiguredError, get_engine, session_scope
from colorme_storage.models import Base, ColoringPage, utcnow
from colorme_storage.objects import EXTENSIONS, ObjectStore, ObjectStoreError, build_key

from .conftest import FakeBucket

SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg>'


def a_record(**overrides: Any) -> PageRecord:
    """A plausible conversion result."""
    record = PageRecord(
        data=SVG,
        content_type="image/svg+xml",
        output_format="svg",
        detail=5,
        thickness=3,
        backend="gemini",
        model="gemini-3.1-flash-image",
        duration_ms=4200,
        source_format="JPEG",
        source_width=512,
        source_height=487,
        source_byte_size=61607,
    )
    return replace(record, **overrides)


# --- configuration --------------------------------------------------------------------------


def test_persistence_is_off_by_default() -> None:
    """With nothing configured the application must run exactly as before."""
    settings = StorageSettings(database_url=None, s3_access_key_id=None, s3_secret_access_key=None)
    assert not settings.enabled
    assert not settings.database_enabled
    assert not settings.objects_enabled


def test_both_halves_are_required() -> None:
    """Rows with nowhere to put bytes, or bytes nothing can find, are not persistence."""
    db_only = StorageSettings(database_url="sqlite://")
    assert db_only.database_enabled
    assert not db_only.enabled

    bucket_only = StorageSettings(s3_access_key_id="k", s3_secret_access_key="s")
    assert bucket_only.objects_enabled
    assert not bucket_only.enabled


def test_engine_requires_a_url() -> None:
    """Using persistence unconfigured is a programming error, not a silent no-op."""
    get_engine.cache_clear()
    with pytest.raises(StorageNotConfiguredError):
        get_engine(StorageSettings(database_url=None))


# --- object keys ----------------------------------------------------------------------------


def test_keys_are_date_partitioned() -> None:
    """A flat bucket becomes unnavigable once pages accumulate."""
    page_id = uuid.UUID("11111111-2222-3333-4444-555555555555")
    when = datetime(2026, 8, 27, 12, 0, tzinfo=UTC)
    assert build_key("pages", "image/svg+xml", when, page_id) == f"pages/2026/08/27/{page_id}.svg"


def test_key_extension_follows_content_type() -> None:
    """A .pdf that is actually SVG would confuse every downstream viewer."""
    when = datetime(2026, 1, 2, tzinfo=UTC)
    assert build_key("p", "application/pdf", when, uuid.uuid4()).endswith(".pdf")
    assert build_key("p", "application/octet-stream", when, uuid.uuid4()).endswith(".bin")


def test_every_supported_format_has_an_extension() -> None:
    """The two deliverables must both map to something meaningful."""
    assert EXTENSIONS["image/svg+xml"] == "svg"
    assert EXTENSIONS["application/pdf"] == "pdf"


# --- object store ---------------------------------------------------------------------------


def test_round_trip(store: ObjectStore) -> None:
    """What goes in comes back out unchanged."""
    stored = store.put("pages/x.svg", SVG, "image/svg+xml")
    assert stored.byte_size == len(SVG)
    assert store.get("pages/x.svg") == SVG


def test_presigned_url_carries_the_expiry(store: ObjectStore, settings: StorageSettings) -> None:
    """Links are time-limited so pages are not published indefinitely."""
    url = store.presigned_url("pages/x.svg")
    assert str(settings.s3_url_expiry_seconds) in url


def test_delete_removes_the_object(store: ObjectStore, bucket: FakeBucket) -> None:
    """Needed to clean up after a failed database write."""
    store.put("pages/x.svg", SVG, "image/svg+xml")
    store.delete("pages/x.svg")
    assert "pages/x.svg" not in bucket.objects


@pytest.mark.parametrize(
    ("operation", "call"),
    [
        ("put_object", lambda s: s.put("k", SVG, "image/svg+xml")),
        ("get_object", lambda s: s.get("k")),
        ("generate_presigned_url", lambda s: s.presigned_url("k")),
        ("delete_object", lambda s: s.delete("k")),
    ],
)
def test_bucket_failures_surface_as_object_store_errors(
    settings: StorageSettings, operation: str, call: Callable[[ObjectStore], object]
) -> None:
    """Transport errors get our own type so callers do not catch botocore internals."""
    store = ObjectStore(settings, client=FakeBucket(fail_on=operation))
    with pytest.raises(ObjectStoreError):
        call(store)


def test_client_requires_credentials() -> None:
    """Building a real client without keys is a configuration error, caught early."""
    with pytest.raises(ObjectStoreError, match="credentials"):
        ObjectStore(StorageSettings(s3_access_key_id=None, s3_secret_access_key=None))


# --- repository -----------------------------------------------------------------------------


def test_save_writes_bytes_and_a_row(prepared: StorageSettings, store: ObjectStore, bucket: FakeBucket) -> None:
    """The page lands in the bucket and a row points at it."""
    page = Repository(prepared, store).save(a_record())

    assert page.object_key in bucket.objects
    assert bucket.objects[page.object_key][0] == SVG

    with session_scope(prepared) as session:
        saved = session.get(ColoringPage, page.id)
        assert saved is not None
        assert saved.backend == "gemini"
        assert saved.detail == 5
        assert saved.byte_size == len(SVG)


def test_the_source_photograph_is_never_stored(
    prepared: StorageSettings, store: ObjectStore, bucket: FakeBucket
) -> None:
    """The whole privacy position rests on this: facts about the photo, never the photo."""
    page = Repository(prepared, store).save(a_record())

    # Only the generated page is in the bucket.
    assert list(bucket.objects) == [page.object_key]
    assert bucket.objects[page.object_key][0] == SVG

    # And no column can hold image bytes.
    columns = {c.name: c.type.python_type for c in ColoringPage.__table__.columns}
    assert bytes not in columns.values()
    assert "source_byte_size" in columns  # the size is kept; the pixels are not


def test_a_failed_row_write_removes_the_uploaded_object(
    settings: StorageSettings, store: ObjectStore, bucket: FakeBucket
) -> None:
    """Otherwise the bucket accumulates orphans nothing references and nothing collects."""
    # No schema was created, so the insert fails.
    get_engine.cache_clear()
    with pytest.raises(Exception, match="coloring_pages"):
        Repository(settings, store).save(a_record())
    assert bucket.objects == {}


def test_fallback_reason_is_recorded(prepared: StorageSettings, store: ObjectStore) -> None:
    """A quality complaint weeks later can be traced to the backend that served it."""
    record = a_record(backend="classical", model=None, fallback_reason="quota")
    page = Repository(prepared, store).save(record)

    with session_scope(prepared) as session:
        saved = session.get(ColoringPage, page.id)
        assert saved is not None
        assert saved.backend == "classical"
        assert saved.fallback_reason == "quota"
        assert saved.model is None


def test_recent_returns_newest_first(prepared: StorageSettings, store: ObjectStore) -> None:
    """The gallery ordering."""
    repo = Repository(prepared, store)
    older = repo.save(a_record(), when=datetime(2026, 1, 1, tzinfo=UTC))
    newer = repo.save(a_record(), when=datetime(2026, 6, 1, tzinfo=UTC))

    assert [p.id for p in repo.recent()] == [newer.id, older.id]


def test_recent_respects_the_limit(prepared: StorageSettings, store: ObjectStore) -> None:
    """A gallery must not load every page ever made."""
    repo = Repository(prepared, store)
    for _ in range(4):
        repo.save(a_record())
    assert len(repo.recent(limit=2)) == 2


def test_url_for_signs_the_stored_key(prepared: StorageSettings, store: ObjectStore) -> None:
    """Pages are linked, not proxied through the application."""
    repo = Repository(prepared, store)
    page = repo.save(a_record())
    assert page.object_key in repo.url_for(page)


def test_repository_builds_its_own_store_when_not_injected(prepared: StorageSettings) -> None:
    """Production passes no store, so one is constructed from settings."""
    repo = Repository(prepared)
    assert repo._store is not None


# --- models ---------------------------------------------------------------------------------


def test_timestamps_are_timezone_aware() -> None:
    """Naive timestamps are ambiguous the moment they cross a boundary."""
    assert utcnow().tzinfo is not None


def test_repr_is_readable() -> None:
    """Shells and logs should not dump every column."""
    page = ColoringPage(id=uuid.uuid4(), output_format="svg", backend="gemini")
    assert "gemini" in repr(page)
    assert "svg" in repr(page)


def test_schema_creates_cleanly(tmp_path: Path) -> None:
    """The declarative metadata is valid DDL, constraints included."""
    engine = create_engine(f"sqlite+pysqlite:///{tmp_path / 'schema.db'}")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        assert session.query(ColoringPage).count() == 0
    engine.dispose()


def test_settings_are_cached() -> None:
    """Re-reading the environment per request would be pure waste."""
    get_storage_settings.cache_clear()
    assert get_storage_settings() is get_storage_settings()
    get_storage_settings.cache_clear()


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("http://rustfs.example", "http://rustfs.example"),
        ("https://rustfs.example", "https://rustfs.example"),
        ("rustfs.example:9000", "http://rustfs.example:9000"),
        ("http://rustfs.example/", "http://rustfs.example"),
        # The misconfiguration this guards against: a full URL pasted over a placeholder that
        # already carried a scheme. boto3 accepts it and then cannot connect.
        ("http://http://rustfs.example", "http://rustfs.example"),
        ("https://http://rustfs.example", "https://rustfs.example"),
    ],
)
def test_endpoint_urls_are_normalised(given: str, expected: str) -> None:
    """A doubled scheme fails at connect time with an unhelpful error, so fix it at load."""
    assert StorageSettings(s3_endpoint_url=given).s3_endpoint_url == expected


def test_blank_endpoint_becomes_none() -> None:
    """An empty value in .env means unset, not an empty host."""
    assert StorageSettings(s3_endpoint_url="   ").s3_endpoint_url is None
    assert StorageSettings(s3_endpoint_url=None).s3_endpoint_url is None


def test_a_scheme_with_no_host_is_rejected() -> None:
    """Better a startup error than a silent misconfiguration."""
    with pytest.raises(ValueError, match="no host"):
        StorageSettings(s3_endpoint_url="http://")


def test_get_returns_a_page_by_id(prepared: StorageSettings, store: ObjectStore) -> None:
    """Needed to serve a stored page back to the browser."""
    repo = Repository(prepared, store)
    saved = repo.save(a_record())
    found = repo.get(saved.id)
    assert found is not None
    assert found.object_key == saved.object_key


def test_get_returns_none_for_an_unknown_id(prepared: StorageSettings, store: ObjectStore) -> None:
    """A missing page is a 404, not an exception."""
    assert Repository(prepared, store).get(uuid.uuid4()) is None


def test_contents_reads_the_stored_bytes(prepared: StorageSettings, store: ObjectStore) -> None:
    """What was uploaded comes back byte for byte."""
    repo = Repository(prepared, store)
    assert repo.contents(repo.save(a_record())) == SVG
