"""Alembic environment.

The URL comes from COLORME_DATABASE_URL rather than alembic.ini, so credentials stay out of
version control and migrations point at the same database the application does.
"""

from alembic import context
from sqlalchemy import engine_from_config, pool

from colorme_storage.config import get_storage_settings
from colorme_storage.models import Base

config = context.config
target_metadata = Base.metadata

settings = get_storage_settings()
if settings.database_url is not None:
    config.set_main_option("sqlalchemy.url", settings.database_url.get_secret_value())


def run_migrations_offline() -> None:
    """Emit SQL without connecting, for review or manual application."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Apply migrations against a live connection."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
