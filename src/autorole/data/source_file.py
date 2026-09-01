"""Small source-file primitives shared by provenance-bound data adapters."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import stat
from typing import BinaryIO, Iterator


def sha256_stream(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def verified_regular_file(
    path: str | Path,
    *,
    expected_sha256: str,
    expected_size_bytes: int,
    label: str,
) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    """Yield one no-follow descriptor and reject identity/content drift."""

    source_path = Path(path)
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise RuntimeError(f"{label} loading requires O_NOFOLLOW")
    descriptor = os.open(source_path, os.O_RDONLY | os.O_CLOEXEC | nofollow)
    with os.fdopen(descriptor, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{label} must be a regular file")
        initial_sha256 = sha256_stream(source)
        if (
            before.st_size != int(expected_size_bytes)
            or initial_sha256 != expected_sha256
        ):
            raise ValueError(f"{label} hash or size mismatch")
        source.seek(0)
        yield source, before
        source.seek(0)
        final_sha256 = sha256_stream(source)
        after = os.fstat(source.fileno())
        identity = lambda value: (
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
        )
        if identity(after) != identity(before) or final_sha256 != initial_sha256:
            raise ValueError(f"{label} changed while loading")


__all__ = ["sha256_stream", "verified_regular_file"]
