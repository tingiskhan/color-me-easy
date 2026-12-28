"""Fixtures. SQLite and a fake bucket, so these run offline with no Postgres and no RustFS."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError
from sqlalchemy import create_engine

from colorme_storage import database
from colorme_storage.config import StorageSettings
from colorme_storage.models import Base
from colorme_storage.objects import GetObjectOutput, ObjectStore


class FakeBucket:
    """An in-memory stand-in for the S3 client surface we actually use."""

    def __init__(self, fail_on: str | None = None) -> None:
        """Optionally raise from the named operation, to exercise error paths."""
        self.objects: dict[str, tuple[bytes, str]] = {}
        self.fail_on = fail_on

    def _guard(self, operation: str) -> None:
        if self.fail_on == operation:
            raise ClientError({"Error": {"Code": "500", "Message": "refused"}}, operation)

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:  # noqa: N803
        """Mirror boto3's keyword names, which are capitalised."""
        self._guard("put_object")
        self.objects[Key] = (Body, ContentType)

    def get_object(self, Bucket: str, Key: str) -> GetObjectOutput:  # noqa: N803
        """Return a body object with .read(), as boto3 does."""
        self._guard("get_object")
        body, _ = self.objects[Key]
        return {"Body": _Body(body)}

    def generate_presigned_url(self, operation: str, Params: dict[str, Any], ExpiresIn: int) -> str:  # noqa: N803
        """Build a fake signed URL."""
        self._guard("generate_presigned_url")
        return f"https://bucket.invalid/{Params['Key']}?expires={ExpiresIn}"

    def delete_object(self, Bucket: str, Key: str) -> None:  # noqa: N803
        """Remove an object."""
        self._guard("delete_object")
        self.objects.pop(Key, None)


class _Body:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data


@pytest.fixture
def settings(tmp_path: Path) -> StorageSettings:
    """Settings pointing at a throwaway SQLite file and a fake bucket."""
    return StorageSettings(
        database_url=f"sqlite+pysqlite:///{tmp_path / 'colorme.db'}",
        s3_access_key_id="key",
        s3_secret_access_key="secret",
        s3_bucket="test-bucket",
    )


def _clear_engine_cache() -> None:
    """Engines are cached per settings object; tests must not inherit each other's."""
    database.get_engine.cache_clear()
    database.get_sessionmaker.cache_clear()


@pytest.fixture
def prepared(settings: StorageSettings) -> Iterator[StorageSettings]:
    """Settings whose schema exists. SQLite on a file, so a second engine sees the same tables."""
    _clear_engine_cache()
    assert settings.database_url is not None
    engine = create_engine(settings.database_url.get_secret_value())
    Base.metadata.create_all(engine)
    engine.dispose()
    yield settings
    _clear_engine_cache()


@pytest.fixture
def bucket() -> FakeBucket:
    """An empty fake bucket."""
    return FakeBucket()


@pytest.fixture
def store(settings: StorageSettings, bucket: FakeBucket) -> ObjectStore:
    """An ObjectStore backed by the fake bucket."""
    return ObjectStore(settings, client=bucket)
