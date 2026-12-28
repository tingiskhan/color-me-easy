"""Database models.

One row per generated colouring page. The row records *how* a page was made - parameters,
which backend drew it, how long it took - and where its bytes live in the object store.

The source photograph is not here, by design. It is the personal data in this system, nothing
downstream needs it, and not storing it is the only way to keep that promise cheaply.
"""

import uuid
from datetime import UTC, datetime
from typing import override

from sqlalchemy import CheckConstraint, DateTime, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    """Timezone-aware now. Naive timestamps are ambiguous the moment they cross a boundary."""
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for every model in this package."""


class ColoringPage(Base):
    """A generated colouring page, and the request that produced it."""

    __tablename__ = "coloring_pages"
    __table_args__ = (
        CheckConstraint("detail BETWEEN 1 AND 10", name="ck_coloring_pages_detail_range"),
        CheckConstraint("thickness BETWEEN 1 AND 5", name="ck_coloring_pages_thickness_range"),
        CheckConstraint("byte_size >= 0", name="ck_coloring_pages_byte_size_non_negative"),
        Index("ix_coloring_pages_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    # --- What was asked for -----------------------------------------------------------------
    detail: Mapped[int] = mapped_column(Integer, nullable=False)
    thickness: Mapped[int] = mapped_column(Integer, nullable=False)
    output_format: Mapped[str] = mapped_column(String(8), nullable=False)

    # --- How it was drawn -------------------------------------------------------------------
    backend: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str | None] = mapped_column(String(64))
    # Null when the image model served the request; set when it fell back, so quality
    # complaints can be traced to a cause after the fact.
    fallback_reason: Mapped[str | None] = mapped_column(String(32))
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    # What the user typed, if anything. A page made with "remove the background text" is not
    # explicable from the sliders alone.
    instructions: Mapped[str | None] = mapped_column(Text)

    # --- About the source, but never the source itself --------------------------------------
    source_format: Mapped[str | None] = mapped_column(String(16))
    source_width: Mapped[int | None] = mapped_column(Integer)
    source_height: Mapped[int | None] = mapped_column(Integer)
    source_byte_size: Mapped[int | None] = mapped_column(Integer)

    # --- Where the bytes live ---------------------------------------------------------------
    object_key: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
    content_type: Mapped[str] = mapped_column(String(64), nullable=False)
    byte_size: Mapped[int] = mapped_column(Integer, nullable=False)

    @override
    def __repr__(self) -> str:
        """Readable in logs and shells without dumping every column."""
        return f"<ColoringPage {self.id} {self.output_format} via {self.backend}>"
