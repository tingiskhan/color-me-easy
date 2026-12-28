"""S3-compatible object storage.

Written against the S3 API with an explicit `endpoint_url`, so it works with RustFS, MinIO or
AWS without changing anything but configuration.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, TypedDict, cast

import boto3
from botocore.client import Config
from botocore.exceptions import BotoCoreError, ClientError

from colorme_storage.config import StorageSettings

EXTENSIONS = {"image/svg+xml": "svg", "application/pdf": "pdf"}


class ObjectStoreError(RuntimeError):
    """The object store rejected an operation or could not be reached."""


class Readable(Protocol):
    """A response body."""

    def read(self) -> bytes:
        """Every remaining byte."""


class GetObjectOutput(TypedDict):
    """The part of a GetObject response used here."""

    Body: Readable


class S3Client(Protocol):
    """The S3 operations used here. boto3 builds its clients at runtime, so it has no types for them."""

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> object:  # noqa: N803
        """Upload an object."""

    def get_object(self, *, Bucket: str, Key: str) -> GetObjectOutput:  # noqa: N803
        """Fetch an object."""

    def generate_presigned_url(self, operation: str, /, *, Params: dict[str, Any], ExpiresIn: int) -> str:  # noqa: N803
        """Sign a URL for an operation."""

    def delete_object(self, *, Bucket: str, Key: str) -> object:  # noqa: N803
        """Remove an object."""


@dataclass(frozen=True)
class StoredObject:
    """Where a page's bytes ended up."""

    bucket: str
    key: str
    content_type: str
    byte_size: int


def build_key(prefix: str, content_type: str, when: datetime, page_id: uuid.UUID) -> str:
    """Date-partitioned key, so a bucket listing stays navigable as pages accumulate."""
    extension = EXTENSIONS.get(content_type, "bin")
    return f"{prefix}/{when:%Y/%m/%d}/{page_id}.{extension}"


class ObjectStore:
    """Thin wrapper over the S3 client, holding the bucket and prefix."""

    def __init__(self, settings: StorageSettings, client: S3Client | None = None) -> None:
        """Build a client from settings unless one is injected (tests do the latter)."""
        self._settings = settings
        self._client = client if client is not None else self._build_client(settings)

    @staticmethod
    def _build_client(settings: StorageSettings) -> S3Client:
        access_key, secret_key = settings.s3_access_key_id, settings.s3_secret_access_key
        if access_key is None or secret_key is None:
            raise ObjectStoreError("no object storage credentials configured")
        client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            region_name=settings.s3_region,
            aws_access_key_id=access_key.get_secret_value(),
            aws_secret_access_key=secret_key.get_secret_value(),
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path" if settings.s3_force_path_style else "auto"},
            ),
        )
        return cast("S3Client", client)

    def put(self, key: str, data: bytes, content_type: str) -> StoredObject:
        """Upload one object, returning where it landed."""
        try:
            self._client.put_object(Bucket=self._settings.s3_bucket, Key=key, Body=data, ContentType=content_type)
        except (BotoCoreError, ClientError) as exc:
            raise ObjectStoreError(f"upload failed: {exc}") from exc
        return StoredObject(self._settings.s3_bucket, key, content_type, len(data))

    def get(self, key: str) -> bytes:
        """Read one object back."""
        try:
            response = self._client.get_object(Bucket=self._settings.s3_bucket, Key=key)
            return response["Body"].read()
        except (BotoCoreError, ClientError, KeyError) as exc:
            raise ObjectStoreError(f"download failed: {exc}") from exc

    def presigned_url(self, key: str) -> str:
        """A time-limited URL, so pages can be linked without proxying bytes through the app."""
        try:
            return self._client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self._settings.s3_bucket, "Key": key},
                ExpiresIn=self._settings.s3_url_expiry_seconds,
            )
        except (BotoCoreError, ClientError) as exc:
            raise ObjectStoreError(f"could not sign a URL: {exc}") from exc

    def delete(self, key: str) -> None:
        """Remove one object. Used when a database write fails after the upload succeeded."""
        try:
            self._client.delete_object(Bucket=self._settings.s3_bucket, Key=key)
        except (BotoCoreError, ClientError) as exc:
            raise ObjectStoreError(f"delete failed: {exc}") from exc
