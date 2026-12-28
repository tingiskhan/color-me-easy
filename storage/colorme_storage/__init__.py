"""Persistence for ColorMe Easy: database models and object storage.

Generated colouring pages and the metadata describing how they were made are kept. Source
photographs are deliberately **not** stored - they are the personal data in this system, and
nothing here needs them once a page has been drawn.
"""

from colorme_storage.config import StorageSettings, get_storage_settings
from colorme_storage.models import Base, ColoringPage
from colorme_storage.objects import ObjectStore, StoredObject
from colorme_storage.repository import PageRecord, Repository

__all__ = [
    "Base",
    "ColoringPage",
    "ObjectStore",
    "PageRecord",
    "Repository",
    "StorageSettings",
    "StoredObject",
    "get_storage_settings",
]
