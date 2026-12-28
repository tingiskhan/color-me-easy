"""Create the coloring_pages table.

Revision ID: 0001
Revises:
Create Date: 2026-08-27
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the table, its constraints and its index."""
    op.create_table(
        "coloring_pages",
        sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("detail", sa.Integer(), nullable=False),
        sa.Column("thickness", sa.Integer(), nullable=False),
        sa.Column("output_format", sa.String(length=8), nullable=False),
        sa.Column("backend", sa.String(length=32), nullable=False),
        sa.Column("model", sa.String(length=64), nullable=True),
        sa.Column("fallback_reason", sa.String(length=32), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("source_format", sa.String(length=16), nullable=True),
        sa.Column("source_width", sa.Integer(), nullable=True),
        sa.Column("source_height", sa.Integer(), nullable=True),
        sa.Column("source_byte_size", sa.Integer(), nullable=True),
        sa.Column("object_key", sa.String(length=512), nullable=False),
        sa.Column("content_type", sa.String(length=64), nullable=False),
        sa.Column("byte_size", sa.Integer(), nullable=False),
        sa.CheckConstraint("detail BETWEEN 1 AND 10", name="ck_coloring_pages_detail_range"),
        sa.CheckConstraint("thickness BETWEEN 1 AND 5", name="ck_coloring_pages_thickness_range"),
        sa.CheckConstraint("byte_size >= 0", name="ck_coloring_pages_byte_size_non_negative"),
        sa.UniqueConstraint("object_key", name="uq_coloring_pages_object_key"),
    )
    op.create_index("ix_coloring_pages_created_at", "coloring_pages", ["created_at"])


def downgrade() -> None:
    """Drop the table and its index."""
    op.drop_index("ix_coloring_pages_created_at", table_name="coloring_pages")
    op.drop_table("coloring_pages")
