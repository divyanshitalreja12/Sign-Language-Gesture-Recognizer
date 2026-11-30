"""WLASL data command compatibility imports."""

from .datasets.acquisition import (
    acquire,
    acquire_archives,
    acquire_mirror,
    download_one,
    locate,
    source_kind,
)
from .datasets.audit import audit, cross_groups
from .datasets.metadata import build_records, fetch_metadata

__all__ = [
    "acquire",
    "acquire_archives",
    "acquire_mirror",
    "download_one",
    "locate",
    "source_kind",
    "audit",
    "cross_groups",
    "build_records",
    "fetch_metadata",
]
