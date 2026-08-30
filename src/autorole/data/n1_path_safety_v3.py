"""Exact lexical absolute paths and descriptor-walk opens for N1 v3."""

from __future__ import annotations

import os
from pathlib import Path
import stat


def exact_absolute_path(value: object, label: str) -> Path:
    """Return one canonical absolute path without resolving or normalizing aliases."""

    if type(value) is str:
        text = value
    elif isinstance(value, os.PathLike):
        text = os.fspath(value)
        if type(text) is not str:
            raise ValueError(f"{label} path-like value must return exact text")
    else:
        raise ValueError(f"{label} must be exact text or a path-like value")
    if not text or "\x00" in text:
        raise ValueError(f"{label} must be a non-empty NUL-free absolute path")
    if text == "/":
        return Path(text)
    if not text.startswith("/") or text.startswith("//") or text.endswith("/"):
        raise ValueError(f"{label} must use one canonical absolute lexical spelling")
    parts = text[1:].split("/")
    if any(part in {"", ".", ".."} for part in parts) or str(Path(text)) != text:
        raise ValueError(f"{label} must use one canonical absolute lexical spelling")
    return Path(text)


def open_absolute_directory(value: object, label: str) -> int:
    """Open every canonical directory component relative to a held root descriptor."""

    path = exact_absolute_path(value, label)
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    current = os.open("/", flags)
    try:
        for part in path.parts[1:]:
            following = os.open(part, flags, dir_fd=current)
            os.close(current); current = following
        return current
    except BaseException:
        os.close(current); raise


def open_absolute_regular(value: object, label: str) -> int:
    """Open one canonical regular file below a descriptor-walked parent."""

    path = exact_absolute_path(value, label)
    if path == Path("/"):
        raise ValueError(f"{label} must name a regular file, not root")
    parent = open_absolute_directory(path.parent, f"{label} parent")
    try:
        descriptor = os.open(
            path.name, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=parent,
        )
    finally:
        os.close(parent)
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(descriptor)
        raise ValueError(f"{label} must be one unaliased regular nofollow file")
    return descriptor


__all__: list[str] = []
