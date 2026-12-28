"""Record the free-text instructions a page was made with.

Revision ID: 0002
Revises: 0001
Create Date: 2026-08-27
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the nullable instructions column."""
    op.add_column("coloring_pages", sa.Column("instructions", sa.Text(), nullable=True))


def downgrade() -> None:
    """Drop it again."""
    op.drop_column("coloring_pages", "instructions")
