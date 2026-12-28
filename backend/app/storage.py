"""Bridge between the conversion pipeline and the persistence package.

Persistence is best-effort and entirely optional. A failed save must never cost the user their
colouring page - they asked for a drawing, not for a database write - so every failure here is
logged and swallowed.
"""

import logging
import uuid
from io import BytesIO
from typing import TypedDict

from PIL import Image, UnidentifiedImageError

from app.config import settings
from app.generative import Options
from app.pipeline import Conversion
from colorme_storage import PageRecord, Repository, get_storage_settings

logger = logging.getLogger(__name__)


class SourceFacts(TypedDict, total=False):
    """What is recorded about a photograph."""

    source_format: str | None
    source_width: int
    source_height: int
    source_byte_size: int


class StoredPage(TypedDict):
    """One gallery entry."""

    id: str
    created_at: str
    format: str
    detail: int
    thickness: int
    url: str


def _source_facts(data: bytes) -> SourceFacts:
    """Facts *about* the photograph. The photograph itself is deliberately never stored."""
    try:
        with Image.open(BytesIO(data)) as img:
            return {
                "source_format": img.format,
                "source_width": img.width,
                "source_height": img.height,
                "source_byte_size": len(data),
            }
    except (UnidentifiedImageError, OSError, ValueError):  # pragma: no cover - already converted
        return {"source_byte_size": len(data)}


def persist(
    data: bytes | None,
    result: Conversion,
    options: Options,
    content_type: str,
    duration_ms: int | None = None,
) -> None:
    """Store a finished page and a row describing how it was made, if storage is configured.

    Args:
        data: The source photograph, or None for a page drawn from a description. Its source
            columns then stay null, which is also how such a page is told apart afterwards.
        result: The finished page.
        options: What the caller asked for.
        content_type: MIME type of the finished page.
        duration_ms: How long the page took to make.
    """
    storage_settings = get_storage_settings()
    if not storage_settings.enabled:
        return

    facts: SourceFacts = _source_facts(data) if data is not None else {}
    record = PageRecord(
        data=result.data,
        content_type=content_type,
        output_format="pdf" if content_type == "application/pdf" else "svg",
        detail=options.detail,
        thickness=options.thickness,
        # Only the image model draws now. The column stays so rows from the retired tracer
        # still read correctly.
        backend="gemini",
        model=settings.gemini_model,
        fallback_reason=None,
        duration_ms=duration_ms,
        instructions=options.instructions or None,
        **facts,
    )
    try:
        Repository(storage_settings).save(record)
    except Exception:
        logger.exception("could not persist the colouring page; serving it anyway")


def recent_pages(limit: int = 24) -> list[StoredPage]:
    """Recently generated pages, newest first, each with a time-limited link to its bytes.

    Degrades to an empty list rather than failing the request: a gallery that cannot load is a
    missing feature, not a broken service.

    Args:
        limit: The most pages to return.

    Returns:
        One entry per page, or an empty list when storage is off or cannot be read.
    """
    storage_settings = get_storage_settings()
    if not storage_settings.enabled:
        return []

    try:
        repository = Repository(storage_settings)
        return [
            {
                "id": str(page.id),
                "created_at": page.created_at.isoformat(),
                "format": page.output_format,
                "detail": page.detail,
                "thickness": page.thickness,
                # Served through this API rather than as a presigned link: same-origin means
                # the page can fetch, print and re-download a stored result, and the bucket
                # need not be reachable from the browser at all.
                "url": f"/api/pages/{page.id}/content",
            }
            for page in repository.recent(limit=limit)
        ]
    except Exception:
        logger.exception("could not list stored pages")
        return []


def page_content(page_id: uuid.UUID) -> tuple[bytes, str] | None:
    """Bytes and content type of one stored page, or None if it is not found."""
    storage_settings = get_storage_settings()
    if not storage_settings.enabled:
        return None
    try:
        repository = Repository(storage_settings)
        page = repository.get(page_id)
        if page is None:
            return None
        return repository.contents(page), page.content_type
    except Exception:
        logger.exception("could not read stored page %s", page_id)
        return None


def storage_status() -> dict[str, object]:
    """Whether pages are being kept, for /api/status."""
    storage_settings = get_storage_settings()
    return {
        "enabled": storage_settings.enabled,
        "bucket": storage_settings.s3_bucket if storage_settings.enabled else None,
    }
