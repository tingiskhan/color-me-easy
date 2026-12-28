"""The one operation the application needs: save a page, then find pages again."""

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select

from colorme_storage.config import StorageSettings
from colorme_storage.database import session_scope
from colorme_storage.models import ColoringPage, utcnow
from colorme_storage.objects import ObjectStore, build_key


@dataclass(frozen=True)
class PageRecord:
    """Everything worth keeping about one conversion.

    Note what is absent: the source photograph. Only facts *about* it are recorded, which is
    enough to debug quality problems without holding anyone's personal photo.
    """

    data: bytes
    content_type: str
    output_format: str
    detail: int
    thickness: int
    backend: str
    model: str | None = None
    fallback_reason: str | None = None
    duration_ms: int | None = None
    instructions: str | None = None
    source_format: str | None = None
    source_width: int | None = None
    source_height: int | None = None
    source_byte_size: int | None = None


class Repository:
    """Writes bytes to the object store and a row describing them to the database."""

    def __init__(self, settings: StorageSettings, store: ObjectStore | None = None) -> None:
        """Use an injected store if given, otherwise build one from settings."""
        self._settings = settings
        self._store = store if store is not None else ObjectStore(settings)

    def save(self, record: PageRecord, when: datetime | None = None) -> ColoringPage:
        """Persist one page. The object is removed again if the row cannot be written.

        Without that cleanup a failed transaction leaves an orphan in the bucket that nothing
        references and nothing will ever collect.

        Args:
            record: The page and the facts about how it was made.
            when: Creation time. Defaults to now.

        Returns:
            The saved row.
        """
        page_id = uuid.uuid4()
        created_at = when or utcnow()
        key = build_key(self._settings.s3_prefix, record.content_type, created_at, page_id)

        stored = self._store.put(key, record.data, record.content_type)
        page = ColoringPage(
            id=page_id,
            created_at=created_at,
            detail=record.detail,
            thickness=record.thickness,
            output_format=record.output_format,
            backend=record.backend,
            model=record.model,
            fallback_reason=record.fallback_reason,
            duration_ms=record.duration_ms,
            instructions=record.instructions,
            source_format=record.source_format,
            source_width=record.source_width,
            source_height=record.source_height,
            source_byte_size=record.source_byte_size,
            object_key=stored.key,
            content_type=stored.content_type,
            byte_size=stored.byte_size,
        )
        try:
            with session_scope(self._settings) as session:
                session.add(page)
        except Exception:
            self._store.delete(key)
            raise
        return page

    def recent(self, limit: int = 50) -> list[ColoringPage]:
        """Most recent pages first - the backing query for a gallery."""
        with session_scope(self._settings) as session:
            statement = select(ColoringPage).order_by(ColoringPage.created_at.desc()).limit(limit)
            return list(session.scalars(statement))

    def get(self, page_id: uuid.UUID) -> ColoringPage | None:
        """One page by id, or None."""
        with session_scope(self._settings) as session:
            return session.get(ColoringPage, page_id)

    def contents(self, page: ColoringPage) -> bytes:
        """The stored bytes of a page."""
        return self._store.get(page.object_key)

    def url_for(self, page: ColoringPage) -> str:
        """A time-limited link to a stored page."""
        return self._store.presigned_url(page.object_key)
