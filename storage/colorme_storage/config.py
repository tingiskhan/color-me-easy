"""Storage configuration, read from the environment.

Persistence is optional. With no database URL and no bucket configured the application runs
exactly as it did before, so local development and CI need neither Postgres nor a bucket.
"""

import re
from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class StorageSettings(BaseSettings):
    """Postgres and S3-compatible object storage settings."""

    model_config = SettingsConfigDict(
        env_prefix="COLORME_",
        env_file=".env",
        extra="ignore",
        frozen=True,
        populate_by_name=True,
    )

    # SQLAlchemy URL, e.g. postgresql+psycopg://user:pass@host:5432/colorme
    database_url: SecretStr | None = None
    database_echo: bool = False
    database_pool_size: int = 5

    # S3-compatible object storage (RustFS, MinIO, AWS...). endpoint_url is what makes this
    # work against a self-hosted bucket rather than AWS.
    s3_endpoint_url: str | None = None
    s3_bucket: str = "colorme-pages"
    s3_region: str = "us-east-1"
    s3_access_key_id: SecretStr | None = None
    s3_secret_access_key: SecretStr | None = None
    # Self-hosted buckets usually need path-style addressing; virtual-host style assumes DNS
    # for every bucket name.
    s3_force_path_style: bool = True
    s3_prefix: str = "pages"
    # How long a shared link to a stored page stays valid.
    s3_url_expiry_seconds: int = Field(default=3600, ge=60)

    @field_validator("s3_endpoint_url")
    @classmethod
    def _normalise_endpoint(cls, value: str | None) -> str | None:
        """Tolerate a host pasted over a placeholder that already carried a scheme.

        `https://HOST:PORT` with HOST replaced by `http://rustfs.example` yields
        `https://http://rustfs.example`, which boto3 accepts and then cannot connect to. Collapse
        repeated schemes and default a bare host to http.

        Args:
            value: The endpoint as configured.

        Returns:
            The endpoint with exactly one scheme, or None if it is unset or blank.

        Raises:
            ValueError: There is a scheme but no host.
        """
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        # Detect the scheme before stripping, or "http://" collapses to a host of "http:".
        scheme = "https" if stripped.lower().startswith("https://") else "http"
        host = re.sub(r"^(https?://)+", "", stripped, flags=re.IGNORECASE).strip("/")
        if not host:
            raise ValueError("s3_endpoint_url has no host")
        return f"{scheme}://{host}"

    @property
    def database_enabled(self) -> bool:
        """Whether a database is configured."""
        return self.database_url is not None

    @property
    def objects_enabled(self) -> bool:
        """Whether an object store is configured."""
        return self.s3_access_key_id is not None and self.s3_secret_access_key is not None

    @property
    def enabled(self) -> bool:
        """Persistence needs both halves: rows to find pages by, and somewhere to put bytes."""
        return self.database_enabled and self.objects_enabled


@lru_cache(maxsize=1)
def get_storage_settings() -> StorageSettings:
    """Cached settings instance. Tests clear the cache to override the environment."""
    return StorageSettings()
