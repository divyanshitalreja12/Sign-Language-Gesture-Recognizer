"""Shared primitives for buffering uploaded videos."""

from pathlib import Path
from typing import BinaryIO

from .errors import ServiceError

MAX_VIDEO_BYTES = 50 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".avi"}


def video_suffix(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    return suffix if suffix in VIDEO_SUFFIXES else ".webm"


def copy_bounded_video(source: BinaryIO, destination: BinaryIO, too_large_detail: str) -> int:
    size = 0
    while chunk := source.read(UPLOAD_CHUNK_BYTES):
        size += len(chunk)
        if size > MAX_VIDEO_BYTES:
            raise ServiceError(413, too_large_detail)
        destination.write(chunk)
    return size
