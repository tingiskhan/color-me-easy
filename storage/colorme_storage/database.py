"""Engine and session plumbing."""

from collections.abc import Generator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from colorme_storage.config import StorageSettings


class StorageNotConfiguredError(RuntimeError):
    """Persistence was used without a database URL. The caller should have checked `enabled`."""


@lru_cache(maxsize=1)
def get_engine(settings: StorageSettings) -> Engine:
    """One engine per settings object; creating engines per request leaks connection pools."""
    if settings.database_url is None:
        raise StorageNotConfiguredError("no database URL configured")
    return create_engine(
        settings.database_url.get_secret_value(),
        echo=settings.database_echo,
        pool_size=settings.database_pool_size,
        pool_pre_ping=True,  # a pooled connection may have been closed by the server
        future=True,
    )


@lru_cache(maxsize=1)
def get_sessionmaker(settings: StorageSettings) -> sessionmaker[Session]:
    """Session factory bound to the cached engine."""
    return sessionmaker(bind=get_engine(settings), expire_on_commit=False)


@contextmanager
def session_scope(settings: StorageSettings) -> Generator[Session]:
    """A transactional session: commit on success, roll back on any exception."""
    session = get_sessionmaker(settings)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
