"""Directory-FD-anchored create-once evidence I/O for OPPORTUNITY v3."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat
from typing import Mapping


_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_ALLOWED_PREFIX = ("runs", "opportunity", "_exploratory")
_AT_EMPTY_PATH = 0x1000
_AT_FDCWD = -100
_AT_SYMLINK_FOLLOW = 0x400


def _link_fd_no_replace(source_fd: int, parent_fd: int, target: str) -> None:
    """Create a target hard link from an already-held descriptor, never a path."""

    library = ctypes.CDLL(None, use_errno=True)
    linkat = library.linkat
    linkat.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    )
    linkat.restype = ctypes.c_int
    result = linkat(
        source_fd,
        b"",
        parent_fd,
        os.fsencode(target),
        _AT_EMPTY_PATH,
    )
    number = ctypes.get_errno()
    if result != 0 and number == errno.ENOENT:
        result = linkat(
            _AT_FDCWD,
            f"/proc/self/fd/{source_fd}".encode("ascii"),
            parent_fd,
            os.fsencode(target),
            _AT_SYMLINK_FOLLOW,
        )
        number = ctypes.get_errno()
    if result == 0:
        return
    if number == errno.EEXIST:
        raise ValueError("pair-interaction refuses to overwrite evidence")
    raise ValueError(
        f"pair-interaction held-descriptor publication failed: errno {number}"
    )


def _write_all(descriptor: int, payload: bytes) -> None:
    offset = 0
    while offset < len(payload):
        written = os.write(descriptor, payload[offset:])
        if written <= 0:
            raise ValueError("pair-interaction evidence write made no progress")
        offset += written


def canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _parts(relative: str | Path) -> tuple[str, ...]:
    path = Path(relative)
    parts = path.parts
    if (
        path.is_absolute()
        or not parts
        or any(part in {"", ".", ".."} for part in parts)
        or tuple(parts[: len(_ALLOWED_PREFIX)]) != _ALLOWED_PREFIX
        or len(parts) <= len(_ALLOWED_PREFIX)
    ):
        raise ValueError("pair-interaction path escapes exploratory directory")
    return parts


def _identity(descriptor: int) -> tuple[int, int]:
    status = os.fstat(descriptor)
    return status.st_dev, status.st_ino


def _open_directory(
    root: Path, parts: tuple[str, ...]
) -> tuple[int, tuple[tuple[int, int], ...]]:
    try:
        descriptor = os.open(
            root, os.O_RDONLY | _DIRECTORY | _CLOEXEC | _NOFOLLOW
        )
    except OSError as error:
        raise ValueError("pair-interaction directory root is unsafe") from error
    identities = [_identity(descriptor)]
    try:
        for part in parts:
            try:
                child = os.open(
                    part,
                    os.O_RDONLY | _DIRECTORY | _CLOEXEC | _NOFOLLOW,
                    dir_fd=descriptor,
                )
            except OSError as error:
                raise ValueError(
                    "pair-interaction path traverses a symlink or missing directory"
                ) from error
            os.close(descriptor)
            descriptor = child
            identities.append(_identity(descriptor))
        return descriptor, tuple(identities)
    except BaseException:
        os.close(descriptor)
        raise


class AnchoredEvidenceFile:
    """Hold one already-open parent directory across checks and publication."""

    def __init__(self, root: Path, relative: str | Path) -> None:
        parts = _parts(relative)
        self._root = root.resolve()
        self._parent_parts = parts[:-1]
        self.relative = Path(*parts).as_posix()
        self.name = parts[-1]
        self._parent_fd, self._directory_identities = _open_directory(
            self._root, self._parent_parts
        )

    def __enter__(self) -> "AnchoredEvidenceFile":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._parent_fd >= 0:
            os.close(self._parent_fd)
            self._parent_fd = -1

    def _lstat(self, name: str) -> os.stat_result | None:
        try:
            return os.stat(name, dir_fd=self._parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return None

    def _open_canonical_parent(self) -> int:
        descriptor, identities = _open_directory(
            self._root, self._parent_parts
        )
        if (
            identities != self._directory_identities
            or identities[-1] != _identity(self._parent_fd)
        ):
            os.close(descriptor)
            raise ValueError(
                "pair-interaction canonical parent directory identity changed"
            )
        return descriptor

    def _verify_canonical_result(self, identity: tuple[int, int]) -> None:
        descriptor = self._open_canonical_parent()
        try:
            try:
                status = os.stat(
                    self.name, dir_fd=descriptor, follow_symlinks=False
                )
            except FileNotFoundError as error:
                raise ValueError(
                    "pair-interaction canonical result is absent"
                ) from error
            if (
                not stat.S_ISREG(status.st_mode)
                or (status.st_dev, status.st_ino) != identity
            ):
                raise ValueError(
                    "pair-interaction canonical result inode changed"
                )
        finally:
            os.close(descriptor)

    def require_absent(self, name: str | None = None) -> None:
        if self._lstat(self.name if name is None else name) is not None:
            raise ValueError("pair-interaction refuses to overwrite evidence")

    def read_regular(self) -> tuple[bytes, dict[str, object]]:
        try:
            descriptor = os.open(
                self.name,
                os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | _CLOEXEC | _NOFOLLOW,
                dir_fd=self._parent_fd,
            )
        except OSError as error:
            raise ValueError("pair-interaction evidence path is unsafe") from error
        try:
            status = os.fstat(descriptor)
            if not stat.S_ISREG(status.st_mode):
                raise ValueError("pair-interaction evidence is not a regular file")
            chunks = []
            while True:
                chunk = os.read(descriptor, 1024 * 1024)
                if not chunk:
                    break
                chunks.append(chunk)
            payload = b"".join(chunks)
        finally:
            os.close(descriptor)
        return payload, {
            "path": self.relative,
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    def acquire_lease(self) -> tuple[str, tuple[int, int]]:
        name = f"{self.name}.lease"
        try:
            descriptor = os.open(
                name,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | _CLOEXEC | _NOFOLLOW,
                0o600,
                dir_fd=self._parent_fd,
            )
        except FileExistsError as error:
            raise ValueError("pair-interaction execution lease already exists") from error
        try:
            os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
            os.fsync(descriptor)
            status = os.fstat(descriptor)
            return name, (status.st_dev, status.st_ino)
        finally:
            os.close(descriptor)

    def release_lease(self, name: str, identity: tuple[int, int]) -> None:
        status = self._lstat(name)
        if (
            status is not None
            and stat.S_ISREG(status.st_mode)
            and (status.st_dev, status.st_ino) == identity
        ):
            os.unlink(name, dir_fd=self._parent_fd)

    def publish_json(self, payload: Mapping[str, object]) -> None:
        self.require_absent()
        temporary = f".{self.name}.tmp.{os.getpid()}.{secrets.token_hex(8)}"
        encoded = (
            json.dumps(
                payload, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            + "\n"
        ).encode("utf-8")
        descriptor = os.open(
            temporary,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | _CLOEXEC | _NOFOLLOW,
            0o600,
            dir_fd=self._parent_fd,
        )
        identity: tuple[int, int] | None = None
        complete = False
        try:
            _write_all(descriptor, encoded)
            os.fsync(descriptor)
            source = os.fstat(descriptor)
            identity = (source.st_dev, source.st_ino)
            canonical_parent = self._open_canonical_parent()
            os.close(canonical_parent)
            _link_fd_no_replace(descriptor, self._parent_fd, self.name)
            published = self._lstat(self.name)
            if (
                published is None
                or not stat.S_ISREG(published.st_mode)
                or (published.st_dev, published.st_ino) != identity
            ):
                raise ValueError(
                    "pair-interaction published inode differs from held descriptor"
                )
            os.fsync(self._parent_fd)
            self._verify_canonical_result(identity)
            complete = True
        finally:
            os.close(descriptor)
            target = self._lstat(self.name)
            if (
                not complete
                and identity is not None
                and target is not None
                and stat.S_ISREG(target.st_mode)
                and (target.st_dev, target.st_ino) == identity
            ):
                os.unlink(self.name, dir_fd=self._parent_fd)
                os.fsync(self._parent_fd)
            status = self._lstat(temporary)
            if (
                identity is not None
                and status is not None
                and (status.st_dev, status.st_ino) == identity
            ):
                os.unlink(temporary, dir_fd=self._parent_fd)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("pair-interaction evidence JSON has duplicate keys")
        result[key] = value
    return result


def read_json(root: Path, relative: str | Path) -> tuple[dict, dict[str, object]]:
    with AnchoredEvidenceFile(root, relative) as evidence:
        raw, record = evidence.read_regular()
    try:
        value = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("pair-interaction evidence JSON is invalid") from error
    if not isinstance(value, dict):
        raise ValueError("pair-interaction evidence JSON must be an object")
    return value, record


__all__ = ["AnchoredEvidenceFile", "canonical_sha256", "read_json"]
